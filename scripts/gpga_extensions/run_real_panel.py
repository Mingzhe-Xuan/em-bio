"""CLI driver: LODO-CV automatic M selection and gene-level Bootstrap CI on any `.npz` panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emfm.evaluation.gpga_extensions import (
    fit_panel_with_M,
    fit_reference_stage,
    gpga_bootstrap_ci,
    select_M_lodo_cv,
)


def _rmse_pct(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(100.0 * np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


def load_panel_npz(path: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    """Load `source_0..source_{K-1}`, `queries`, and optional `truth` from `.npz`."""
    with np.load(path, allow_pickle=False) as arrays:
        if "queries" not in arrays.files:
            raise ValueError("Input .npz must contain 'queries'")
        queries = np.atleast_2d(np.asarray(arrays["queries"], dtype=float))
        names = [n for n in arrays.files if n.startswith("source_")]
        if len(names) < 2 or set(names) != {f"source_{k}" for k in range(len(names))}:
            raise ValueError("Input .npz must contain source_0, source_1, ... for K >= 2 types")
        source = [np.asarray(arrays[f"source_{k}"], dtype=float) for k in range(len(names))]
        truth = np.atleast_2d(np.asarray(arrays["truth"], dtype=float)) if "truth" in arrays.files else None
    return source, queries, truth


def run_real_panel(
    input_path: Path,
    out_dir: Path,
    *,
    candidates: list[int] = [1, 2, 4, 8],
    n_pseudo_per_donor: int = 6,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
    identity: str = "real_panel",
) -> dict:
    source, queries, truth = load_panel_npz(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_result = select_M_lodo_cv(
        source,
        candidates=candidates,
        n_pseudo_per_donor=n_pseudo_per_donor,
        identity=f"{identity}_lodo",
        seed=seed,
    )
    best_M = cv_result["best_M"]

    # Fit Stage 1 at selected M and compute per-sample point estimates + 95% CIs
    stage1_best = fit_reference_stage(source, identity=f"{identity}_M{best_M}", num_programs=best_M)
    weights_list, ci_low_list, ci_high_list, se_list, boot_times = [], [], [], [], []
    for idx, q in enumerate(queries):
        ci = gpga_bootstrap_ci(
            q,
            stage1_best,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + 1000 + idx,
            mode="gene",
        )
        weights_list.append(ci["weights"])
        ci_low_list.append(ci["ci_low"])
        ci_high_list.append(ci["ci_high"])
        se_list.append(ci["boot_se"])
        boot_times.append(ci["elapsed_sec"])

    weights_best = np.stack(weights_list, axis=0)
    ci_low = np.stack(ci_low_list, axis=0)
    ci_high = np.stack(ci_high_list, axis=0)
    boot_se = np.stack(se_list, axis=0)

    # Also fit fixed M=4 baseline for direct comparison
    weights_fixed4, _ = fit_panel_with_M(source, queries, identity=f"{identity}_M4", num_programs=4)

    summary: dict = {
        "input": str(input_path),
        "n_queries": int(queries.shape[0]),
        "n_genes": int(queries.shape[1]),
        "n_types": int(len(source)),
        "n_donors": int(source[0].shape[1]),
        "lodo_cv": cv_result,
        "selected_M": int(best_M),
        "bootstrap_n_boot": int(n_boot),
        "bootstrap_alpha": float(alpha),
        "bootstrap_mean_sec_per_query": float(np.mean(boot_times)),
        "mean_ci_width_pct": float(100.0 * np.mean(ci_high - ci_low)),
    }

    if truth is not None:
        summary["rmse_selected_M_pct"] = _rmse_pct(weights_best, truth)
        summary["rmse_fixed_M4_pct"] = _rmse_pct(weights_fixed4, truth)
        covered = (truth >= ci_low) & (truth <= ci_high)
        summary["empirical_ci_coverage_pct"] = float(100.0 * np.mean(covered))

    np.savez_compressed(
        out_dir / "panel_extension_fit.npz",
        rna_contributions=weights_best,
        rna_contributions_fixed4=weights_fixed4,
        ci_low=ci_low,
        ci_high=ci_high,
        boot_se=boot_se,
        program=np.asarray(stage1_best["parts"]["count"], dtype=int),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPGA LODO-CV and gene-level bootstrap on a panel .npz")
    parser.add_argument("--input", type=Path, required=True, help="Path to panel .npz")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--candidates", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--n-pseudo-per-donor", type=int, default=6)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--identity", type=str, default="real_panel")
    args = parser.parse_args()

    summary = run_real_panel(
        args.input,
        args.out,
        candidates=args.candidates,
        n_pseudo_per_donor=args.n_pseudo_per_donor,
        n_boot=args.n_boot,
        alpha=args.alpha,
        seed=args.seed,
        identity=args.identity,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
