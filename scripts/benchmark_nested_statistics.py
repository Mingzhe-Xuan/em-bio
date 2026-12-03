"""RNA-only nested statistical comparators using the same predictor task payloads."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--drugs", nargs="+", default=["Dex", "Nutlin", "SAHA", "BMS"])
    parser.add_argument("--doses", nargs="+", type=float, default=[1., 10.])
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--initializations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", choices=('pooled', 'replicate-macro'), default='pooled')
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real statistical comparisons require Slurm")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    if args.max_iter < 1 or args.initializations < 1:
        parser.error("Positive fitting budgets are required")
    import numpy as np
    from emfm.data.prediction_task import project_gene_samples, validate_task_requests
    from emfm.models.empirical import EmpiricalDose
    from emfm.models.mixture_regression import DoseMixtureEM
    from emfm.models.direct_regression import DoseMixtureDirect
    from emfm.models.shared_states import SharedStateDoseEM
    from emfm.evaluation.distributions import sliced_wasserstein, centered_sliced_wasserstein, rmse
    from emfm.evaluation.prediction import replicate_distribution_scores, selection_score

    prep = json.loads((args.data_dir / "config.json").read_text())
    preparation = json.loads((args.data_dir / "completed.json").read_text())
    validate_task_requests(prep, preparation, args.drugs, args.doses, args.selection_metric)
    output = Path("runs/nested-statistics") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(commit=commit, job_id=os.environ["SLURM_JOB_ID"],
                  scope="RNA-only nested exploration; no target embeddings read")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def payload(path):
        with np.load(path, allow_pickle=False) as handle:
            return {k: handle[k] for k in handle.files if k != "embeddings"}

    def fit(family, k, training):
        before = time.perf_counter()
        doses, target = training["doses"], project_gene_samples(training["genes"], training)
        if family in ("control_empirical", "empirical_nearest", "empirical_adjacent_mixture"):
            keep = doses == 0 if family == "control_empirical" else np.ones(len(doses), dtype=bool)
            model = EmpiricalDose(interpolate=family == "empirical_adjacent_mixture").fit(doses[keep], target[keep])
            details = {"selected_initialization": None}
        else:
            candidates = []
            for init in range(args.initializations):
                common = {"components": k, "max_iter": args.max_iter, "seed": args.seed + init}
                if family == "polynomial_em":
                    model = DoseMixtureEM(degree=2, **common)
                elif family == "polynomial_direct":
                    model = DoseMixtureDirect(degree=2, **common)
                else:
                    model = SharedStateDoseEM(covariance_type="diagonal" if family == "shared_diagonal_em" else "full", **common)
                candidates.append(model.fit(doses, target))
            chosen = max(range(len(candidates)), key=lambda i: candidates[i].objective_history_[-1])
            model = candidates[chosen]
            details = {"selected_initialization": chosen,
                       "initialization_objectives": [float(x.objective_history_[-1]) for x in candidates],
                       "iterations": int(model.iterations_), "stop_reason": model.stop_reason_}
        return model, {**details, "fit_seconds_all_initializations": time.perf_counter() - before}

    def evaluate(model, training, query, dose):
        size = min(512, max(128, len(query["genes"])))
        samples = [model.sample(dose, size, seed=args.seed + seed) for seed in range(3)]
        scores = [sliced_wasserstein(query["pca_targets"], x, seed=args.seed) for x in samples]
        centered = [centered_sliced_wasserstein(query["pca_targets"], x, seed=args.seed) for x in samples]
        mean = model.mean([dose])[0]
        gene_mean = mean @ (np.sqrt(training["pca_variance"])[:, None] * training["pca_components"]) + training["pca_mean"]
        return {"projected_sw1_mean": float(np.mean(scores)), "projected_sw1_mc_std": float(np.std(scores)),
                "centered_projected_sw1_mean": float(np.mean(centered)),
                "centered_projected_sw1_mc_std": float(np.std(centered)),
                "mean_rmse_selected_genes": rmse(query["genes"].mean(0), gene_mean),
                "mean_rmse_latent": rmse(query["pca_targets"].mean(0), mean),
                **replicate_distribution_scores(samples, query, args.seed)}

    all_rows = []
    for drug in args.drugs:
        for dose in args.doses:
            started = time.perf_counter()
            folder = args.data_dir / f"{drug}_{dose:g}"
            inner, validation = payload(folder / "inner_train.npz"), payload(folder / "inner_evaluation.npz")
            choices = []
            for family in ("control_empirical", "empirical_nearest", "empirical_adjacent_mixture",
                           "polynomial_em", "polynomial_direct", "shared_diagonal_em", "shared_full_em"):
                for k in ([None] if "empirical" in family else [1, 2, 3]):
                    candidate_started = time.perf_counter()
                    model, details = fit(family, k, inner)
                    scores = evaluate(model, inner, validation, prep["validation_dose"])
                    choices.append({"family": family, "components": k, "fit": details,
                                    "validation": scores, "candidate_seconds": time.perf_counter() - candidate_started})
            def best(group):
                return min(group, key=lambda x: (selection_score(x['validation'], args.selection_metric), x["components"] or 0, x["family"]))
            strategies = {f"{family}_selected": best([x for x in choices if x["family"] == family])
                          for family in ("polynomial_em", "polynomial_direct", "shared_diagonal_em", "shared_full_em")}
            strategies.update({family: next(x for x in choices if x["family"] == family)
                               for family in ("control_empirical", "empirical_nearest", "empirical_adjacent_mixture")})
            strategies["em_validation_selected"] = best([x for x in choices if x["family"].endswith("_em")])
            strategies["empirical_validation_selected"] = best([x for x in choices if x["family"] in
                ("empirical_nearest", "empirical_adjacent_mixture")])
            em_k = strategies["polynomial_em_selected"]["components"]
            strategies["polynomial_direct_at_em_k"] = next(x for x in choices if
                x["family"] == "polynomial_direct" and x["components"] == em_k)
            trace = {"drug": drug, "dose_encoded": dose, "validation_choices": choices,
                     "selected": {k: {"family": v["family"], "components": v["components"]} for k, v in strategies.items()}}
            (output / f"selection_{drug}_{dose:g}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
            outer = payload(folder / "outer_train.npz")
            fitted = {}
            for selected in strategies.values():
                key = (selected["family"], selected["components"])
                if key not in fitted:
                    fitted[key] = fit(*key, outer)
            # Selection and every final fit are complete before opening outer targets.
            query = payload(folder / "outer_evaluation.npz")
            for strategy, selected in strategies.items():
                family, k = selected["family"], selected["components"]
                model, details = fitted[(family, k)]
                before = time.perf_counter()
                scores = evaluate(model, outer, query, dose)
                if strategy == "em_validation_selected":
                    search = [x for x in choices if x["family"].endswith("_em")]
                elif strategy == "empirical_validation_selected":
                    search = [x for x in choices if x["family"] in ("empirical_nearest", "empirical_adjacent_mixture")]
                else:
                    search = [x for x in choices if x["family"] == family]
                row = {"drug": drug, "dose_encoded": dose, "model": strategy, "selected_family": family,
                       "selected_components": k, "train_cells": len(outer["genes"]), "test_cells": len(query["genes"]),
                       "search_seconds": sum(x["candidate_seconds"] for x in search),
                       "prediction_and_evaluation_seconds": time.perf_counter() - before, **details, **scores}
                all_rows.append(row)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row, allow_nan=False), flush=True)
            print(json.dumps({"drug": drug, "dose_encoded": dose,
                              "all_statistical_strategy_seconds": time.perf_counter() - started}), flush=True)
    (output / "completed.json").write_text(json.dumps(
        {"commit": commit, "job_id": os.environ["SLURM_JOB_ID"], "cases": len(all_rows),
         "data_dir": str(args.data_dir), "scope": config["scope"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
