"""Exploratory held-out-dose benchmark; real-data compute requires Slurm."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

try:
    import resource
except ImportError:
    resource = None

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from emfm.data.preprocessing import TrainingRepresentation
from emfm.data.sciplex2 import read_observations, recover_metadata
from emfm.data.splits import dose_holdout
from emfm.evaluation.distributions import rmse, sliced_wasserstein, centered_sliced_wasserstein
from emfm.models.empirical import EmpiricalDose
from emfm.models.direct_regression import DoseMixtureDirect
from emfm.models.mixture_regression import DoseMixtureEM
from emfm.models.diagnostics import write_fit_artifacts
from emfm.models.shared_states import SharedStateDoseEM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sciplex2/raw/srivatsan_2020_sciplex2.h5ad"))
    parser.add_argument("--manifest", type=Path, default=Path("data/sciplex2/sources/hashSampleSheet.txt"))
    parser.add_argument("--drugs", nargs="+", choices=["Dex", "Nutlin", "SAHA", "BMS"], default=["Dex"])
    parser.add_argument("--doses", nargs="+", type=float, default=[1., 10.])
    parser.add_argument("--training-plate", choices=["A", "B"])
    parser.add_argument("--genes", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=10)
    parser.add_argument("--components", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--initializations", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--include-direct", action="store_true")
    parser.add_argument("--include-shared-states", action="store_true",
                        help="Exploratory stable-state proportions; interpolation only")
    parser.add_argument("--allow-local-development", action="store_true",
                        help="Explicit development-only exception; project policy requires user authorization")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("pilot_%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    if any(dose <= 0 for dose in args.doses):
        parser.error("Hold out positive doses; zero-dose cells are reserved for calibration controls")
    if not os.environ.get("SLURM_JOB_ID") and not args.allow_local_development:
        parser.error("Real-data benchmark must run through the Slurm entry point")
    if Path(args.run_id).name != args.run_id:
        parser.error("run-id must be a directory name")
    output = Path("runs/sciplex2") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(commit=commit, slurm_job=os.environ.get("SLURM_JOB_ID"),
                  execution="slurm" if os.environ.get("SLURM_JOB_ID") else "local-development",
                  platform=platform.platform(), python=sys.version,
                  packages={name: version(name) for name in ["numpy", "scipy", "h5py", "scikit-learn"]},
                  threads=os.environ.get("OMP_NUM_THREADS"), stage="exploratory-no-FM-comparison")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    records, identity_summary = recover_metadata(args.data, args.manifest)
    observations = read_observations(args.data)
    assert [r["cell_id"] for r in records] == [r["cell_id"] for r in observations]
    for record, observation in zip(records, observations, strict=True):
        record["accepted"] = bool(record["accepted"] and observation["ncounts"] >= 500
                                  and observation["ngenes"] >= 500 and observation["percent_mito"] <= 20)
    with h5py.File(args.data, "r") as handle:
        group = handle["X"]
        counts = csr_matrix((group["data"][()], group["indices"][()], group["indptr"][()]),
                            shape=tuple(group.attrs["shape"]))
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0):
        raise ValueError("Raw count matrix contains nonfinite or negative entries")
    if not np.allclose(counts.data, np.rint(counts.data), rtol=0, atol=1e-6):
        raise ValueError("This benchmark requires raw integer UMI counts, not pre-normalized values")
    row_totals = np.asarray(counts.sum(axis=1)).ravel()
    annotated_totals = np.asarray([observation["ncounts"] for observation in observations])
    summary = {"hash_qc_cells": identity_summary["accepted_cells_hash_qc_only"],
               "hash_and_rna_qc_cells": sum(r["accepted"] for r in records),
               "rna_qc": {"min_counts": 500, "min_genes": 500, "max_percent_mito": 20},
               "raw_integer_counts_verified": True,
               "matrix_row_sums_match_ncounts": bool(np.allclose(row_totals, annotated_totals))}
    (output / "cohort.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    all_results = []
    for drug in args.drugs:
        for dose in args.doses:
            train, test = dose_holdout(records, drug, dose, args.training_plate)
            before = time.perf_counter()
            representation = TrainingRepresentation(args.genes, args.dimensions, args.seed).fit(counts[train])
            train_target = representation.transform(counts[train])
            test_target = representation.transform(counts[test])
            test_features = representation.features(counts[test])
            preprocess_seconds = time.perf_counter() - before
            train_doses = np.asarray([records[i]["dose_encoded"] for i in train])
            split = {"drug": drug, "dose_encoded": dose, "train_cells": len(train), "test_cells": len(test),
                     "training_plate": args.training_plate, "preprocess_seconds": preprocess_seconds,
                     "genes": len(representation.feature_indices_), "dimensions": train_target.shape[1],
                     "task": "extrapolation" if dose > train_doses.max() or dose < train_doses.min() else "interpolation"}
            np.savez_compressed(output / f"split_{drug}_{dose:g}.npz", train_indices=train, test_indices=test,
                                feature_indices=representation.feature_indices_)
            specifications = [("control_empirical", None), ("empirical_nearest", None),
                              ("empirical_adjacent_mixture", None)]
            specifications += [(f"mixture_em_k{k}", k) for k in args.components]
            if args.include_direct:
                specifications += [(f"mixture_direct_k{k}", k) for k in args.components]
            if args.include_shared_states:
                if split["task"] != "interpolation":
                    raise ValueError("Shared-state comparison supports interpolation only")
                specifications += [(f"shared_state_{covariance}_em_k{k}", k)
                                   for covariance in ["diagonal", "full"] for k in args.components]
            for name, component_count in specifications:
                before = time.perf_counter()
                if component_count is None:
                    keep = train_doses == 0 if name == "control_empirical" else np.ones(len(train_doses), dtype=bool)
                    model = EmpiricalDose(interpolate=(name == "empirical_adjacent_mixture")).fit(
                        train_doses[keep], train_target[keep])
                else:
                    shared = name.startswith("shared_state_")
                    estimator = (SharedStateDoseEM if shared else
                                 DoseMixtureDirect if name.startswith("mixture_direct") else DoseMixtureEM)
                    extra = ({"covariance_type": "diagonal" if "diagonal" in name else "full"}
                             if shared else {"degree": 2})
                    candidates, initialization_seconds = [], []
                    seeds = [args.seed + start for start in range(args.initializations)]
                    for seed in seeds:
                        fit_started = time.perf_counter()
                        candidates.append(estimator(components=component_count, **extra,
                                                    max_iter=args.max_iter, seed=seed).fit(
                                                        train_doses, train_target))
                        initialization_seconds.append(time.perf_counter() - fit_started)
                    selected_index = max(range(len(candidates)),
                                         key=lambda i: candidates[i].objective_history_[-1])
                    model = candidates[selected_index]
                fit_seconds = time.perf_counter() - before
                diagnostic_started = time.perf_counter()
                if component_count is not None:
                    write_fit_artifacts(output, f"fit_{drug}_{dose:g}_{name}", candidates,
                                        seeds, initialization_seconds, selected_index)
                diagnostic_seconds = time.perf_counter() - diagnostic_started
                before = time.perf_counter()
                mean = model.mean([dose])[0]
                samples = [model.sample(dose, min(512, max(128, len(test))), seed=args.seed + seed)
                           for seed in range(3)]
                predict_seconds = time.perf_counter() - before
                distances = [sliced_wasserstein(test_target, sample, seed=args.seed) for sample in samples]
                centered_distances = [centered_sliced_wasserstein(test_target, sample, seed=args.seed)
                                      for sample in samples]
                result = {**split, "model": name, "fit_seconds_all_initializations": fit_seconds,
                          "predict_seconds_three_draws": predict_seconds,
                          "projected_sw1_mean": float(np.mean(distances)),
                          "projected_sw1_mc_std": float(np.std(distances)),
                          "centered_projected_sw1_mean": float(np.mean(centered_distances)),
                          "centered_projected_sw1_mc_std": float(np.std(centered_distances)),
                          "fit_artifact_seconds": diagnostic_seconds,
                          "mean_rmse_latent": rmse(test_target.mean(axis=0), mean),
                          "mean_rmse_selected_genes": rmse(test_features.mean(axis=0), representation.inverse(mean)),
                          "process_peak_rss_kib": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                   if resource is not None and sys.platform.startswith("linux") else None)}
                if component_count is not None:
                    result.update(iterations=model.iterations_, rejected_iteration=model.rejected_iteration_)
                    result.update(train_log_likelihood_per_cell=float(model.log_prob(
                                      train_doses, train_target).mean()),
                                  heldout_log_likelihood_per_cell=float(model.log_prob(
                                      np.full(len(test), dose), test_target).mean()),
                                  training_penalized_objective=float(model.objective_history_[-1]),
                                  selected_initialization=int(selected_index), stop_reason=model.stop_reason_)
                all_results.append(result)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, allow_nan=False) + "\n")
                print(json.dumps(result, allow_nan=False), flush=True)
    (output / "completed.json").write_text(json.dumps({"cases": len(all_results), "commit": commit,
                                                       "scope": "Exploratory statistical baselines only; no FM claim."}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
