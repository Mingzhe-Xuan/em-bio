"""Core GPGA-AutoM & uncertainty extension routines built directly on `emfm`.

Zero modifications to existing `emfm` estimators. Provides:
1. `fit_reference_stage`, `fit_single_query`, `fit_panel_with_M`:
   Official count-supported MAP-EM + amplitude-profiled SLSQP for any M >= 1.
2. `select_M_lodo_cv`:
   Reference-only Leave-One-Donor-Out (LODO) pseudo-bulk cross-validation with
   optional 1-SE parsimony rule (prefers smaller M within `parsimony_se * SE`
   of the minimum CV RMSE to prevent over-partitioning when M >= M*).
3. `fit_panel_auto_M`:
   End-to-end GPGA-AutoM estimator supporting three selection/combination modes:
   - "parsimony" (default): selects smallest M within `parsimony_se` SE of min CV RMSE.
   - "min": selects strict argmin M of LODO-CV RMSE.
   - "bma": exponentially-weighted simplex model averaging across candidate Ms
     using LODO-CV RMSEs (reduces selection variance on small-donor references).
4. `gpga_bootstrap_ci`:
   Warm-started gene-level nonparametric bootstrap (and read-level comparison)
   for per-sample percentile confidence intervals.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from emfm.evaluation.count_supported_programs.fitting import (
    fit_case,
    prepare_count_programs,
)
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PROTOCOL_NAME = "deconvolution-count-supported-programs-v1"


def load_base_protocol(
    name: str = DEFAULT_PROTOCOL_NAME,
    *,
    repo_root: Path | None = None,
) -> dict:
    """Load an official JSON protocol from `configs/`."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    path = root / "configs" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_plan(num_programs: int, *, base_plan: dict | None = None) -> dict:
    plan = copy.deepcopy(load_base_protocol() if base_plan is None else base_plan)
    plan["program_groups"] = int(num_programs)
    return plan


def fit_reference_stage(
    source: Sequence[np.ndarray],
    identity: str,
    num_programs: int = 4,
    *,
    smoothing: Sequence[float] | None = None,
    fractional: bool = False,
    base_plan: dict | None = None,
) -> dict:
    """Run GPGA Stage 1 (reference smoothing + count-supported program MAP-EM)."""
    if num_programs < 1:
        raise ValueError(f"num_programs must be >= 1, got {num_programs}")
    plan = _load_plan(num_programs, base_plan=base_plan)
    smooth = [0.5] * len(source) if smoothing is None else list(smoothing)
    reference, common = source_reference(source, smooth)
    n_genes = reference.shape[0]

    if num_programs == 1:
        parts = {"count": np.zeros(n_genes, dtype=int)}
        learned = {"converged": True, "status": "single_program"}
    else:
        parts, _, learned = prepare_count_programs(
            reference,
            source,
            plan,
            identity,
            common_reference=common,
            allow_fractional_counts=fractional,
        )
        if not learned["converged"]:
            raise ValueError(f"Reference {identity} (M={num_programs}): {learned['status']}")

    return {
        "reference": reference,
        "common": common,
        "parts": parts,
        "plan": plan,
        "learned": learned,
        "num_programs": int(num_programs),
    }


def fit_single_query(
    query: np.ndarray,
    stage1: dict,
    *,
    partition_key: str = "count",
    fractional: bool = False,
    raw_joint: np.ndarray | None = None,
) -> np.ndarray:
    """Run GPGA Stage 2 on a single bulk query count vector using a Stage 1 fit."""
    query = np.asarray(query, dtype=float)
    reference = stage1["reference"]
    plan = stage1["plan"]
    parts = stage1["parts"]
    if raw_joint is None:
        settings = ProgramFitSettings(**plan["fit_settings"])
        seed_model = TemplateGeneContext(query, reference, np.empty((len(query), 0)))
        seed = fit_strict_free(seed_model, settings=settings)
        raw_joint = seed["joint_weights"]
    method = "shared_count4" if partition_key == "count" else "shared_count_random4"
    result = fit_case(
        query,
        reference,
        method,
        parts,
        plan,
        raw_joint=raw_joint,
        allow_fractional_counts=fractional,
        safe_trial_evaluation=True,
    )
    if not result["converged"]:
        raise ValueError(f"Query fit failed: {result['status']}")
    return np.asarray(result["weights"], dtype=float)


def fit_panel_with_M(
    source: Sequence[np.ndarray],
    queries: np.ndarray,
    identity: str,
    num_programs: int = 4,
    *,
    smoothing: Sequence[float] | None = None,
    partition_key: str = "count",
    fractional: bool = False,
    base_plan: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit GPGA on a batch of bulk queries for any program count M >= 1."""
    stage1 = fit_reference_stage(
        source,
        identity,
        num_programs=num_programs,
        smoothing=smoothing,
        fractional=fractional,
        base_plan=base_plan,
    )
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    shares = [
        fit_single_query(q, stage1, partition_key=partition_key, fractional=fractional)
        for q in queries
    ]
    return np.stack(shares, axis=0), np.asarray(stage1["parts"][partition_key], dtype=int)


def select_M_lodo_cv(
    source: Sequence[np.ndarray],
    candidates: Iterable[int] = (1, 2, 4, 8),
    *,
    n_pseudo_per_donor: int = 6,
    depth: int = 200_000,
    dirichlet_alpha: float = 1.5,
    parsimony_se: float = 1.0,
    paired_se: bool = True,
    bma_temperature: float | None = None,
    identity: str = "lodo_cv",
    seed: int = 42,
    smoothing: Sequence[float] | None = None,
    base_plan: dict | None = None,
) -> dict:
    """Automatically select program count M via Leave-One-Donor-Out pseudo-bulk CV.

    Supports both:
    - `best_M_min`: strict argmin of LODO-CV RMSE.
    - `best_M` (parsimony rule): smallest candidate M whose LODO-CV RMSE is
      within `parsimony_se * SE(best_M_min)` of the minimum, preventing
      unnecessary over-partitioning when M >= M*.
    - `bma_weights`: normalized exponential weights over candidate Ms for soft
      simplex model averaging (`GPGA-AutoM-BMA`).

    Works on matched multi-donor panels (S >= 3 donors) and ragged multi-source
    panels (using min(S_k) stratified holdout folds when widths differ).
    """
    t0 = time.perf_counter()
    source_arr = [np.asarray(x, dtype=float) for x in source]
    n_types = len(source_arr)
    donor_counts = [x.shape[1] for x in source_arr]
    n_folds = min(donor_counts)
    if n_folds < 3:
        raise ValueError(f"LODO-CV requires at least 3 donors/sources per type, got widths {donor_counts}")

    cand_list = sorted({int(m) for m in candidates})
    if not cand_list or any(m < 1 for m in cand_list):
        raise ValueError(f"candidates must be nonempty positive integers, got {cand_list}")

    rng = np.random.default_rng(seed)
    per_m_errors: dict[int, list[float]] = {m: [] for m in cand_list}
    per_donor_rmse: dict[int, dict[int, float]] = {d: {} for d in range(n_folds)}

    for held_out in range(n_folds):
        train_source = []
        held_cols = []
        for k in range(n_types):
            s_k = donor_counts[k]
            # Hold out index `held_out` (for ragged panels, hold out fold slice)
            hold_idx = [i for i in range(s_k) if i % n_folds == held_out]
            keep_idx = [i for i in range(s_k) if i % n_folds != held_out]
            train_source.append(source_arr[k][:, keep_idx])
            col = np.maximum(source_arr[k][:, hold_idx].sum(axis=1), 0.0) + 0.5
            held_cols.append(col / col.sum())
        held_profiles = np.column_stack(held_cols)

        true_weights = rng.dirichlet(np.full(n_types, dirichlet_alpha), size=n_pseudo_per_donor)
        pseudo_queries = np.stack(
            [rng.multinomial(depth, held_profiles @ w) for w in true_weights],
            axis=0,
        )

        for m in cand_list:
            stage1 = fit_reference_stage(
                train_source,
                identity=f"{identity}_d{held_out}_M{m}",
                num_programs=m,
                smoothing=smoothing,
                base_plan=base_plan,
            )
            preds = np.stack(
                [fit_single_query(q, stage1) for q in pseudo_queries],
                axis=0,
            )
            sample_rmse = 100.0 * np.sqrt(np.mean((preds - true_weights) ** 2, axis=1))
            per_m_errors[m].extend(sample_rmse.tolist())
            per_donor_rmse[held_out][m] = float(np.mean(sample_rmse))

    cv_rmse_by_M = {m: float(np.mean(per_m_errors[m])) for m in cand_list}
    cv_se_by_M = {
        m: float(np.std(per_m_errors[m], ddof=1) / np.sqrt(len(per_m_errors[m])))
        for m in cand_list
    }

    best_M_min = min(cand_list, key=lambda m: (cv_rmse_by_M[m], m))
    min_errs = np.asarray(per_m_errors[best_M_min], dtype=float)
    paired_se_by_M: dict[int, float] = {}
    for m in cand_list:
        diffs = np.asarray(per_m_errors[m], dtype=float) - min_errs
        paired_se_by_M[m] = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0

    threshold = cv_rmse_by_M[best_M_min] + float(parsimony_se) * cv_se_by_M[best_M_min]
    if paired_se:
        best_M_parsimony = min(
            m
            for m in cand_list
            if cv_rmse_by_M[m] <= cv_rmse_by_M[best_M_min] + float(parsimony_se) * paired_se_by_M[m] + 1e-12
        )
    else:
        best_M_parsimony = min(m for m in cand_list if cv_rmse_by_M[m] <= threshold)

    # Exponentially weighted BMA scores over candidate Ms
    min_rmse = cv_rmse_by_M[best_M_min]
    temp = float(max(cv_se_by_M[best_M_min], 0.05)) if bma_temperature is None else float(bma_temperature)
    logits = np.array([-(cv_rmse_by_M[m] - min_rmse) / temp for m in cand_list], dtype=float)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    bma_weights = {m: float(p) for m, p in zip(cand_list, probs)}

    return {
        "best_M": int(best_M_parsimony),
        "best_M_parsimony": int(best_M_parsimony),
        "best_M_min": int(best_M_min),
        "parsimony_se": float(parsimony_se),
        "parsimony_threshold": float(threshold),
        "candidates": cand_list,
        "cv_rmse_by_M": cv_rmse_by_M,
        "cv_se_by_M": cv_se_by_M,
        "paired_se_by_M": paired_se_by_M,
        "use_paired_se": bool(paired_se),
        "bma_weights": bma_weights,
        "per_donor_rmse": per_donor_rmse,
        "n_donors": int(n_folds),
        "ragged_sources": len(set(donor_counts)) > 1,
        "n_pseudo_per_donor": int(n_pseudo_per_donor),
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def fit_panel_auto_M(
    source: Sequence[np.ndarray],
    queries: np.ndarray,
    identity: str = "gpga_autom",
    *,
    candidates: Iterable[int] = (1, 2, 4, 8),
    strategy: str = "parsimony",
    parsimony_se: float = 1.0,
    paired_se: bool = True,
    min_donors_for_cv: int = 4,
    fallback_M: int = 4,
    n_pseudo_per_donor: int = 6,
    seed: int = 42,
    smoothing: Sequence[float] | None = None,
    fractional: bool = False,
    base_plan: dict | None = None,
) -> dict:
    """End-to-end GPGA-AutoM: select or combine M via reference-only LODO-CV, then fit queries.

    Parameters
    ----------
    strategy : {"parsimony", "min", "bma"}
        - "parsimony": fit using `best_M_parsimony` (1-SE rule, default).
        - "min": fit using strict `best_M_min`.
        - "bma": fit all candidates with weight >= 0.01 and return the convex
          LODO-CV BMA combination on the probability simplex.
    """
    if strategy not in {"parsimony", "min", "bma"}:
        raise ValueError(f"Unsupported strategy {strategy!r}; choose 'parsimony', 'min', or 'bma'")

    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    n_folds = min(np.asarray(x).shape[1] for x in source)
    if n_folds < int(min_donors_for_cv):
        chosen_M = int(fallback_M)
        weights, labels = fit_panel_with_M(
            source,
            queries,
            identity=f"{identity}_fallback_M{chosen_M}",
            num_programs=chosen_M,
            smoothing=smoothing,
            fractional=fractional,
            base_plan=base_plan,
        )
        return {
            "weights": weights,
            "program": labels,
            "selected_M": chosen_M,
            "strategy": strategy,
            "small_sample_fallback": True,
            "cv": {
                "small_sample_fallback": True,
                "n_donors": int(n_folds),
                "min_donors_for_cv": int(min_donors_for_cv),
                "fallback_M": chosen_M,
                "best_M": chosen_M,
                "best_M_parsimony": chosen_M,
                "best_M_min": chosen_M,
            },
        }

    cv = select_M_lodo_cv(
        source,
        candidates=candidates,
        n_pseudo_per_donor=n_pseudo_per_donor,
        parsimony_se=parsimony_se,
        paired_se=paired_se,
        identity=f"{identity}_cv",
        seed=seed,
        smoothing=smoothing,
        base_plan=base_plan,
    )

    if strategy in {"parsimony", "min"}:
        chosen_M = cv["best_M_parsimony"] if strategy == "parsimony" else cv["best_M_min"]
        weights, labels = fit_panel_with_M(
            source,
            queries,
            identity=f"{identity}_M{chosen_M}",
            num_programs=chosen_M,
            smoothing=smoothing,
            fractional=fractional,
            base_plan=base_plan,
        )
        return {
            "weights": weights,
            "program": labels,
            "selected_M": int(chosen_M),
            "strategy": strategy,
            "small_sample_fallback": False,
            "cv": cv,
        }

    # BMA convex combination over active candidates
    active = [(m, w) for m, w in cv["bma_weights"].items() if w >= 0.01]
    norm = sum(w for _, w in active)
    combined = np.zeros((queries.shape[0], len(source)), dtype=float)
    per_m_weights = {}
    for m, w in active:
        preds_m, _ = fit_panel_with_M(
            source,
            queries,
            identity=f"{identity}_bma_M{m}",
            num_programs=m,
            smoothing=smoothing,
            fractional=fractional,
            base_plan=base_plan,
        )
        per_m_weights[m] = preds_m
        combined += (w / norm) * preds_m
    combined /= np.maximum(combined.sum(axis=1, keepdims=True), 1e-12)
    return {
        "weights": combined,
        "selected_M": int(cv["best_M_parsimony"]),
        "bma_active_weights": {m: float(w / norm) for m, w in active},
        "strategy": "bma",
        "small_sample_fallback": False,
        "cv": cv,
    }


def gpga_bootstrap_ci(
    query: np.ndarray,
    stage1: dict,
    *,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
    mode: str = "gene",
    max_boot_iterations: int = 300,
) -> dict:
    """Fast per-sample bootstrap confidence intervals for GPGA RNA contributions."""
    t0 = time.perf_counter()
    query = np.asarray(query, dtype=float)
    reference = stage1["reference"]
    labels = np.asarray(stage1["parts"]["count"], dtype=int)
    plan = copy.deepcopy(stage1["plan"])
    plan["fit_settings"]["max_iterations"] = int(max_boot_iterations)
    n_genes = len(query)

    settings = ProgramFitSettings(**stage1["plan"]["fit_settings"])
    seed_model = TemplateGeneContext(query, reference, np.empty((n_genes, 0)))
    base_raw_joint = fit_strict_free(seed_model, settings=settings)["joint_weights"]
    point_est = fit_single_query(query, stage1, raw_joint=base_raw_joint)
    rng = np.random.default_rng(seed)

    boot_weights = []
    if mode == "gene":
        for _ in range(n_boot):
            idx = rng.integers(0, n_genes, size=n_genes)
            q_b = query[idx]
            ref_b = reference[idx]
            ref_b = ref_b / np.maximum(ref_b.sum(axis=0, keepdims=True), 1e-12)
            _, compacted = np.unique(labels[idx], return_inverse=True)
            stage1_b = {
                "reference": ref_b,
                "parts": {"count": compacted},
                "plan": plan,
            }
            try:
                w_b = fit_single_query(q_b, stage1_b, raw_joint=base_raw_joint)
                boot_weights.append(w_b)
            except ValueError:
                continue
    elif mode == "read":
        total_reads = int(max(round(float(query.sum())), 1))
        probs = np.maximum(query, 0.0)
        probs = probs / probs.sum()
        for _ in range(n_boot):
            q_b = rng.multinomial(total_reads, probs).astype(float)
            try:
                w_b = fit_single_query(q_b, stage1, raw_joint=base_raw_joint)
                boot_weights.append(w_b)
            except ValueError:
                continue
    else:
        raise ValueError(f"Unsupported bootstrap mode: {mode!r}")

    if not boot_weights:
        raise RuntimeError(f"All {n_boot} bootstrap replicates failed to converge")

    samples = np.stack(boot_weights, axis=0)
    ci_low = np.quantile(samples, alpha / 2.0, axis=0)
    ci_high = np.quantile(samples, 1.0 - alpha / 2.0, axis=0)
    boot_se = np.std(samples, axis=0, ddof=1) if len(samples) > 1 else np.zeros_like(point_est)

    return {
        "weights": point_est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "boot_se": boot_se,
        "boot_samples": samples,
        "n_converged": int(len(samples)),
        "mode": mode,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
