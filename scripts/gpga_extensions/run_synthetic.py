"""CLI driver: Controlled synthetic stress tests, LODO-CV, and Bootstrap calibration."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

from emfm.evaluation.gpga_extensions import (
    fit_panel_with_M,
    fit_reference_stage,
    fit_single_query,
    gpga_bootstrap_ci,
    load_base_protocol,
    select_M_lodo_cv,
)


def rmse_pct(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(100.0 * np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


def fit_nnls_baseline(source: list[np.ndarray], query: np.ndarray) -> np.ndarray:
    cols = []
    for x in source:
        p = np.maximum(x.mean(axis=1), 0.0) + 0.5
        cols.append(p / p.sum())
    s_mat = np.column_stack(cols)
    q_norm = np.asarray(query, dtype=float)
    q_norm = q_norm / max(q_norm.sum(), 1e-12)
    w, _ = nnls(s_mat, q_norm)
    return w / w.sum() if w.sum() > 0 else np.full(len(source), 1.0 / len(source))


def generate_synthetic_instance(
    rng: np.random.Generator,
    *,
    G: int = 160,
    K: int = 4,
    S: int = 6,
    M_true: int = 4,
    delta_ref: float = 0.7,
    delta_target: float = 1.0,
    rho_type_specific: float = 0.0,
    nb_phi: float = 0.0,
    depth: int = 200_000,
) -> dict:
    groups = np.arange(G) % M_true
    base = rng.lognormal(0.0, 0.9, size=(G, K))
    for k in range(K):
        marker_mask = (np.arange(G) // M_true) % K == k
        base[marker_mask, k] *= 3.5

    if M_true == 1 or delta_ref == 0.0:
        ref_shift = np.ones((M_true, S))
    else:
        ref_shift = np.exp(rng.normal(0.0, delta_ref, size=(M_true, S)))

    source = [rng.poisson(120.0 * base[:, k : k + 1] * ref_shift[groups, :]).astype(int) for k in range(K)]

    u_true = rng.dirichlet(np.full(K, 1.5))
    if M_true == 1 or delta_target == 0.0:
        log_shift = np.zeros((M_true, K))
    else:
        s_shared = rng.normal(0.0, delta_target, size=(M_true, 1))
        s_type = rng.normal(0.0, delta_target, size=(M_true, K))
        log_shift = np.sqrt(1.0 - rho_type_specific) * s_shared + np.sqrt(rho_type_specific) * s_type
    shift_gk = np.exp(log_shift[groups, :])

    phi_base = base / base.sum(axis=0, keepdims=True)
    adapted_contrib = phi_base * shift_gk * u_true[None, :]
    type_totals = adapted_contrib.sum(axis=0)
    q_true = type_totals / type_totals.sum()
    p_bulk = adapted_contrib.sum(axis=1)
    p_bulk = p_bulk / p_bulk.sum()

    if nb_phi <= 0.0:
        query = rng.multinomial(depth, p_bulk).astype(int)
    else:
        mu_g = depth * p_bulk
        rate_g = rng.gamma(shape=1.0 / nb_phi, scale=nb_phi * mu_g)
        query = rng.poisson(np.maximum(rate_g, 0.0)).astype(int)

    return {"source": source, "query": query, "q_true": q_true, "groups": groups}


def run_synthetic_suite(out_dir: Path, *, cfg: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = cfg["synthetic_stress"]
    R1 = int(sc["study1_replicates"])
    R2 = int(sc["study2_replicates"])
    R3 = int(sc["study3_replicates"])
    n_boot = int(sc["study3_n_boot"])
    G, K, S, depth = int(sc["genes"]), int(sc["types"]), int(sc["donors"]), int(sc["depth"])
    methods = ["GPGA", "No-Adapt", "Random-4", "NNLS"]

    t0 = time.perf_counter()
    res_1a = {}
    for rho in sc["type_specific_rhos"]:
        errs = {m: [] for m in methods}
        for r in range(R1):
            rng = np.random.default_rng(10000 + int(rho * 100) * 100 + r)
            inst = generate_synthetic_instance(
                rng, G=G, K=K, S=S, M_true=4, delta_ref=0.7, delta_target=1.0,
                rho_type_specific=rho, nb_phi=0.0, depth=depth,
            )
            src, q, truth = inst["source"], inst["query"], inst["q_true"]
            s1_m4 = fit_reference_stage(src, identity=f"s1a_rho{rho}_r{r}", num_programs=4)
            s1_m1 = fit_reference_stage(src, identity=f"s1a_m1_rho{rho}_r{r}", num_programs=1)
            errs["GPGA"].append(rmse_pct(fit_single_query(q, s1_m4, partition_key="count"), truth))
            errs["Random-4"].append(rmse_pct(fit_single_query(q, s1_m4, partition_key="count_random"), truth))
            errs["No-Adapt"].append(rmse_pct(fit_single_query(q, s1_m1, partition_key="count"), truth))
            errs["NNLS"].append(rmse_pct(fit_nnls_baseline(src, q), truth))
        res_1a[str(rho)] = {
            m: {"mean": float(np.mean(errs[m])), "se": float(np.std(errs[m], ddof=1) / np.sqrt(R1))}
            for m in methods
        }

    res_1b = {}
    for phi in sc["nb_overdispersion_phis"]:
        errs = {m: [] for m in methods}
        for r in range(R1):
            rng = np.random.default_rng(20000 + int(phi * 100) * 100 + r)
            inst = generate_synthetic_instance(
                rng, G=G, K=K, S=S, M_true=4, delta_ref=0.7, delta_target=1.0,
                rho_type_specific=0.0, nb_phi=phi, depth=depth,
            )
            src, q, truth = inst["source"], inst["query"], inst["q_true"]
            s1_m4 = fit_reference_stage(src, identity=f"s1b_phi{phi}_r{r}", num_programs=4)
            s1_m1 = fit_reference_stage(src, identity=f"s1b_m1_phi{phi}_r{r}", num_programs=1)
            errs["GPGA"].append(rmse_pct(fit_single_query(q, s1_m4, partition_key="count"), truth))
            errs["Random-4"].append(rmse_pct(fit_single_query(q, s1_m4, partition_key="count_random"), truth))
            errs["No-Adapt"].append(rmse_pct(fit_single_query(q, s1_m1, partition_key="count"), truth))
            errs["NNLS"].append(rmse_pct(fit_nnls_baseline(src, q), truth))
        res_1b[str(phi)] = {
            m: {"mean": float(np.mean(errs[m])), "se": float(np.std(errs[m], ddof=1) / np.sqrt(R1))}
            for m in methods
        }

    candidates = cfg["lodo_cv"]["candidates"]
    res_2 = {}
    for M_true in sc["lodo_true_Ms"]:
        errs_cv, errs_f4, errs_or, errs_m1, chosen, times = [], [], [], [], [], []
        for r in range(R2):
            rng = np.random.default_rng(30000 + M_true * 100 + r)
            inst = generate_synthetic_instance(
                rng, G=G, K=K, S=S, M_true=M_true,
                delta_ref=0.0 if M_true == 1 else 0.75,
                delta_target=0.0 if M_true == 1 else 1.0,
                depth=depth,
            )
            src, q, truth = inst["source"], inst["query"], inst["q_true"]
            cv = select_M_lodo_cv(
                src, candidates=candidates, n_pseudo_per_donor=4,
                identity=f"s2_M{M_true}_r{r}", seed=40000 + M_true * 100 + r,
            )
            chosen.append(cv["best_M"])
            times.append(cv["elapsed_sec"])
            w_cv, _ = fit_panel_with_M(src, q, f"s2_eval_cv_{M_true}_{r}", num_programs=cv["best_M"])
            w_f4, _ = fit_panel_with_M(src, q, f"s2_eval_f4_{M_true}_{r}", num_programs=4)
            w_or, _ = fit_panel_with_M(src, q, f"s2_eval_or_{M_true}_{r}", num_programs=M_true)
            w_m1, _ = fit_panel_with_M(src, q, f"s2_eval_m1_{M_true}_{r}", num_programs=1)
            errs_cv.append(rmse_pct(w_cv[0], truth))
            errs_f4.append(rmse_pct(w_f4[0], truth))
            errs_or.append(rmse_pct(w_or[0], truth))
            errs_m1.append(rmse_pct(w_m1[0], truth))
        res_2[str(M_true)] = {
            "lodo_cv_rmse": {"mean": float(np.mean(errs_cv)), "se": float(np.std(errs_cv, ddof=1) / np.sqrt(R2))},
            "fixed4_rmse": {"mean": float(np.mean(errs_f4)), "se": float(np.std(errs_f4, ddof=1) / np.sqrt(R2))},
            "oracle_rmse": {"mean": float(np.mean(errs_or)), "se": float(np.std(errs_or, ddof=1) / np.sqrt(R2))},
            "noadapt_rmse": {"mean": float(np.mean(errs_m1)), "se": float(np.std(errs_m1, ddof=1) / np.sqrt(R2))},
            "selected_M_counts": {str(c): int(chosen.count(c)) for c in candidates},
            "exact_match_rate": float(np.mean([m == M_true for m in chosen])),
            "mean_cv_sec": float(np.mean(times)),
        }

    res_3 = {}
    for phi in sc["bootstrap_phis"]:
        g_cov, r_cov, g_w, r_w, g_t = [], [], [], [], []
        for r in range(R3):
            rng = np.random.default_rng(50000 + int(phi * 100) * 100 + r)
            inst = generate_synthetic_instance(
                rng, G=G, K=K, S=S, M_true=4, delta_ref=0.7, delta_target=1.0, nb_phi=phi, depth=depth
            )
            src, q, truth = inst["source"], inst["query"], inst["q_true"]
            s1 = fit_reference_stage(src, identity=f"s3_phi{phi}_r{r}", num_programs=4)
            gb = gpga_bootstrap_ci(q, s1, n_boot=n_boot, alpha=0.05, seed=60000 + r, mode="gene")
            rb = gpga_bootstrap_ci(q, s1, n_boot=n_boot, alpha=0.05, seed=70000 + r, mode="read")
            g_cov.extend(((truth >= gb["ci_low"]) & (truth <= gb["ci_high"])).astype(float).tolist())
            r_cov.extend(((truth >= rb["ci_low"]) & (truth <= rb["ci_high"])).astype(float).tolist())
            g_w.extend((100.0 * (gb["ci_high"] - gb["ci_low"])).tolist())
            r_w.extend((100.0 * (rb["ci_high"] - rb["ci_low"])).tolist())
            g_t.append(gb["elapsed_sec"])
        res_3[str(phi)] = {
            "gene_coverage_pct": float(100.0 * np.mean(g_cov)),
            "read_coverage_pct": float(100.0 * np.mean(r_cov)),
            "gene_mean_width_pct": float(np.mean(g_w)),
            "read_mean_width_pct": float(np.mean(r_w)),
            "gene_mean_sec": float(np.mean(g_t)),
        }

    summary = {
        "study1a_type_specific": res_1a,
        "study1b_overdispersion": res_1b,
        "study2_lodo_cv": res_2,
        "study3_bootstrap": res_3,
        "total_runtime_sec": float(time.perf_counter() - t0),
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPGA synthetic extension benchmark suite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=str, default="deconvolution-gpga-extensions-v1")
    args = parser.parse_args()
    cfg = load_base_protocol(args.protocol)
    run_synthetic_suite(args.out, cfg=cfg)


if __name__ == "__main__":
    main()
