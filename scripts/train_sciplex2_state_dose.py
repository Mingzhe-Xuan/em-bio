"""Nested task adaptation of published ST; outer query expression is never read."""

import argparse
from contextlib import redirect_stdout
import copy
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--drugs", nargs="+", default=["Dex"])
    parser.add_argument("--doses", nargs="+", type=float, default=[1., 10.])
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[1e-4, 3e-5])
    parser.add_argument("--steps", nargs="+", type=int, default=[100, 300, 1000])
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--set-size", type=int, default=256)
    parser.add_argument("--sets-per-step", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", choices=('pooled', 'replicate-macro'), default='pooled')
    parser.add_argument("--initialization", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--condition-initialization", choices=("zero", "published-drug-mean", 'published-panobinostat-dose'), default="zero")
    parser.add_argument('--panobinostat-profile', type=Path, default=Path('configs/panobinostat-published-prior.json'))
    parser.add_argument("--variance-calibration", choices=("none", "training-trace"), default="none")
    parser.add_argument("--integration-smoke", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real task adaptation requires a Slurm GPU allocation")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    if (not all(0 < lr < 1 for lr in args.learning_rates) or min(args.steps) < 1
            or args.warmup_steps < 0 or not 1 <= args.set_size <= 256 or not 1 <= args.sets_per_step <= 16):
        parser.error("Invalid learning rate, step budget or native set size")
    import numpy as np
    import torch
    from emfm.models.state_transition import load_state_transition
    from emfm.models.state_dose_adapter import adapt_state_to_dose, load_adapted_state_task
    from emfm.models.state_dose_training import fit_state_task, predict_genes, training_trace_calibration
    from emfm.evaluation.calibration import scale_about_sample_mean
    from emfm.data.prediction_task import project_gene_samples, validate_task_requests
    from emfm.evaluation.distributions import sliced_wasserstein, centered_sliced_wasserstein, rmse
    from emfm.evaluation.prediction import replicate_distribution_scores, selection_score

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Exactly one allocated CUDA device is required")
    prep = json.loads((args.data_dir / "config.json").read_text())
    preparation = json.loads((args.data_dir / "completed.json").read_text())
    validate_task_requests(prep, preparation, args.drugs, args.doses, args.selection_metric)
    panobinostat_prior = args.condition_initialization == 'published-panobinostat-dose' or (
        args.condition_initialization == 'published-drug-mean' and args.drugs != ['Dex'])
    if panobinostat_prior:
        from emfm.adapters.published_dose import require_panobinostat_task
        require_panobinostat_task(prep, preparation, args.drugs, args.doses)
    if (prep["expected_width"] != 2058 or prep["embedding_repository"] != "arcinstitute/SE-600M"
            or prep["commit"] != preparation["commit"]):
        raise ValueError("Published ST requires verified SE-600M 2058-dimensional inputs")
    output = Path("runs/state-dose") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(commit=commit, job_id=os.environ["SLURM_JOB_ID"],
        scope="integration-smoke-only" if args.integration_smoke else "exploratory-nested-State-ST-forecast",
        selection="inner dose only; outer query RNA/embeddings never read by trainer",
        data_commit=prep["commit"], embedding_revision=prep["embedding_revision"])
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    source = "cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"
    model_dir, manifest = "models/state-st-se-tahoe", "configs/state-st-se-tahoe-assets.json"
    condition_prior, condition_provenance, condition_spec = None, None, None
    if panobinostat_prior:
        from emfm.adapters.state_metadata import load_panobinostat_prior
        condition_prior, condition_provenance, condition_spec = load_panobinostat_prior(
            'models/state-st-se-metadata', 'configs/state-st-se-metadata-assets.json', args.panobinostat_profile,
            mode='dose' if args.condition_initialization == 'published-panobinostat-dose' else 'mean')
    elif args.condition_initialization == "published-drug-mean":
        from emfm.adapters.state_metadata import load_dexamethasone_prior
        condition_prior, condition_provenance = load_dexamethasone_prior(
            "models/state-st-se-metadata", "configs/state-st-se-metadata-assets.json")

    def payload(path):
        with np.load(path, allow_pickle=False) as handle:
            return {key: handle[key] for key in handle.files}

    def initialize(training):
        torch.manual_seed(args.seed)
        model, hp, release = load_state_transition(model_dir, source, manifest)
        if args.initialization == "random":
            cls = type(model)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(args.seed)
            with redirect_stdout(io.StringIO()):
                model = cls(**copy.deepcopy(hp)).cuda()
        torch.manual_seed(args.seed)
        model, new, adaptation = adapt_state_to_dose(
            model, training["feature_symbols"].tolist(), training["genes"].mean(axis=0),
            condition_width=condition_prior.shape[1] if condition_prior is not None else 3,
            condition_prior=condition_prior, condition_spec=condition_spec)
        adaptation["condition_prior_provenance"] = condition_provenance
        return model, new, hp, {"verified_release_contract": release,
                               "actual_initialization": args.initialization, "adaptation": adaptation}

    def validate(model, training, query, dose):
        size = min(512, max(128, len(query["genes"])))
        samples = [predict_genes(model, training, dose, size, args.seed + seed, args.set_size)
                   for seed in range(3)]
        calibration = {}
        if args.variance_calibration == "training-trace":
            scale, calibration = training_trace_calibration(model, training, args.seed, args.set_size)
            samples = [scale_about_sample_mean(x, scale) for x in samples]
        projected = [project_gene_samples(x, training) for x in samples]
        scores = [sliced_wasserstein(query["pca_targets"], x, seed=args.seed) for x in projected]
        centered = [centered_sliced_wasserstein(query["pca_targets"], x, seed=args.seed) for x in projected]
        macro = replicate_distribution_scores(projected, query, args.seed)
        score = selection_score({'projected_sw1_mean': float(np.mean(scores)), **macro}, args.selection_metric)
        return {"validation_projected_sw1": float(np.mean(scores)),
                "validation_sw1_mc_std": float(np.std(scores)),
                "validation_centered_sw1": float(np.mean(centered)),
                "training_only_variance_calibration": calibration,
                "validation_gene_mean_rmse": rmse(query["genes"].mean(0), np.concatenate(samples).mean(0)),
                "validation_selection_score": score, "validation_replicate_metrics": macro}

    results = []
    for drug in args.drugs:
        for dose in args.doses:
            fold_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            folder = output / f"{drug}_{dose:g}"
            folder.mkdir()
            data_folder = args.data_dir / folder.name
            inner = payload(data_folder / "inner_train.npz")
            validation = payload(data_folder / "inner_evaluation.npz")
            if not np.all(validation["doses"] == prep["validation_dose"]):
                raise ValueError("Validation dose differs from frozen preparation")
            if args.selection_metric == 'replicate-macro' and 'replicate_ids' not in validation:
                raise ValueError('Replicate-macro selection requires source replicate labels')
            choices = []
            for candidate, lr in enumerate(args.learning_rates):
                model, new, _, loading = initialize(inner)
                def callback(current, step):
                    metrics = validate(current, inner, validation, prep["validation_dose"])
                    print(json.dumps({"drug": drug, "outer_dose": dose, "candidate": candidate,
                                      "learning_rate": lr, "step": step, **metrics}), flush=True)
                    return metrics
                fitted = fit_state_task(model, new, inner, learning_rate=lr, steps=max(args.steps),
                    seed=args.seed, set_size=args.set_size, sets_per_step=args.sets_per_step, warmup_steps=args.warmup_steps,
                    checkpoints=args.steps, on_checkpoint=callback)
                (folder / f"candidate_{candidate}.json").write_text(json.dumps(
                    {"loading": loading, "fit": fitted}, indent=2), encoding="utf-8")
                choices.extend({"candidate": candidate, "learning_rate": lr, "steps": point["step"],
                                "validation_projected_sw1": point["validation_projected_sw1"],
                                "validation_selection_score": point['validation_selection_score']}
                               for point in fitted["curve"] if "validation_projected_sw1" in point)
                del model, new
                gc.collect()
                torch.cuda.empty_cache()
            selected = min(choices, key=lambda x: (x["validation_selection_score"], x["steps"], x["learning_rate"]))
            (folder / "selection.json").write_text(json.dumps(
                {"all_choices": choices, "selected": selected}, indent=2), encoding="utf-8")
            # Outer labels are deliberately never opened; only training payload and request metadata are used.
            outer = payload(data_folder / "outer_train.npz")
            model, new, hp, loading = initialize(outer)
            fitted = fit_state_task(model, new, outer, learning_rate=selected["learning_rate"],
                steps=selected["steps"], seed=args.seed, set_size=args.set_size, sets_per_step=args.sets_per_step,
                warmup_steps=args.warmup_steps)
            (folder / "final_fit.json").write_text(json.dumps(
                {"loading": loading, "fit": fitted}, indent=2), encoding="utf-8")
            reference = predict_genes(model, outer, dose, 8, args.seed, args.set_size)
            artifact_started = time.perf_counter()
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"state_dict": state, "native_hyperparameters": hp,
                        "adaptation": loading["adaptation"], "initialization": args.initialization,
                        "commit": commit, "drug": drug, "dose": dose}, folder / "task_state.pt")
            del state, model, new
            gc.collect()
            torch.cuda.empty_cache()
            model, _ = load_adapted_state_task(folder / "task_state.pt", model_dir, source, manifest)
            np.testing.assert_allclose(reference,
                predict_genes(model, outer, dose, 8, args.seed, args.set_size), atol=1e-5, rtol=1e-5)
            artifact_seconds = time.perf_counter() - artifact_started
            request = next(x for x in preparation["splits"] if x["drug"] == drug
                           and x["outer_dose"] == dose and x["stage"] == "outer")
            size = min(512, max(128, request["evaluation_cells"]))
            prediction_started = time.perf_counter()
            predicted = np.stack([predict_genes(model, outer, dose, size, args.seed + seed, args.set_size)
                                  for seed in range(3)])
            prediction_seconds = time.perf_counter() - prediction_started
            calibration = {}
            if args.variance_calibration == "training-trace":
                scale, calibration = training_trace_calibration(model, outer, args.seed, args.set_size)
                original_mean = predicted.mean(axis=1)
                predicted = np.stack([scale_about_sample_mean(x, scale) for x in predicted])
                np.testing.assert_allclose(original_mean, predicted.mean(axis=1), atol=2e-6, rtol=2e-6)
                (folder / "calibration.json").write_text(json.dumps(calibration, indent=2))
            np.savez_compressed(folder / "predictions.npz", genes=predicted,
                                feature_symbols=outer["feature_symbols"])
            result = {"drug": drug, "dose_encoded": dose, "selected": selected,
                      "predicted_shape": list(predicted.shape), "prediction_seconds_three_draws": prediction_seconds,
                      "artifact_and_restore_seconds": artifact_seconds,
                      "checkpoint_replay_verified": True, "total_fold_seconds": time.perf_counter() - fold_started,
                      "variance_calibration": args.variance_calibration,
                      "training_only_variance_calibration": calibration,
                      "negative_expression_fraction": float(np.mean(predicted < 0)),
                      "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "scope": config["scope"]}
            results.append(result)
            (folder / "completed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    (output / "completed.json").write_text(json.dumps(
        {"commit": commit, "job_id": os.environ["SLURM_JOB_ID"], "folds": results, "scope": config["scope"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
