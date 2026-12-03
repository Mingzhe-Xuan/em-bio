"""Training-only variance calibration; outer RNA targets are never opened."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real variance calibration requires a Slurm GPU allocation")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    import numpy as np
    import torch
    from emfm.models.state_dose_adapter import load_adapted_state_task
    from emfm.models.state_dose_training import training_trace_calibration
    from emfm.evaluation.calibration import scale_about_sample_mean

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Exactly one allocated CUDA device required")
    original = json.loads((args.prediction_dir / "config.json").read_text())
    completed = json.loads((args.prediction_dir / "completed.json").read_text())
    if (original["scope"] != "exploratory-nested-State-ST-forecast"
            or completed["commit"] != original["commit"]
            or original.get("variance_calibration") not in (None, "none")):
        raise ValueError("Completed uncalibrated task forecasts required")
    output = Path("runs/state-dose") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {**original, "commit": commit, "job_id": os.environ["SLURM_JOB_ID"],
              "run_id": args.run_id, "variance_calibration": "training-condition-balanced-global-trace",
              "source_prediction_dir": str(args.prediction_dir), "source_prediction_commit": original["commit"],
              "calibration_selection": "fixed training-only formula; no query RNA or test score"}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    results = []
    for base in completed["folds"]:
        if not base["checkpoint_replay_verified"]:
            raise ValueError("Source checkpoint replay required")
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        name = f"{base['drug']}_{base['dose_encoded']:g}"
        folder = output / name
        folder.mkdir()
        with np.load(Path(original["data_dir"]) / name / "outer_train.npz", allow_pickle=False) as handle:
            training = {k: handle[k] for k in handle.files}
        source = args.prediction_dir / name
        model, _ = load_adapted_state_task(source / "task_state.pt", "models/state-st-se-tahoe",
            "cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src",
            "configs/state-st-se-tahoe-assets.json")
        scale, calibration = training_trace_calibration(model, training, original["seed"], original["set_size"])
        (folder / "calibration.json").write_text(json.dumps(calibration, indent=2))
        with np.load(source / "predictions.npz", allow_pickle=False) as handle:
            values, symbols = handle["genes"], handle["feature_symbols"]
        if not np.array_equal(symbols, training["feature_symbols"]):
            raise ValueError("Source prediction gene order mismatch")
        transformed = np.stack([scale_about_sample_mean(x, scale) for x in values])
        np.testing.assert_allclose(values.mean(axis=1), transformed.mean(axis=1), atol=2e-6, rtol=2e-6)
        np.savez_compressed(folder / "predictions.npz", genes=transformed, feature_symbols=symbols)
        seconds = time.perf_counter() - started
        result = {**base, "variance_calibration": config["variance_calibration"], "calibration_scale": scale,
                  "calibration_seconds_including_loading_and_artifacts": seconds,
                  "source_total_fold_seconds": base["total_fold_seconds"],
                  "total_fold_seconds": base["total_fold_seconds"] + seconds,
                  "base_checkpoint_replay_verified": True, "mean_preservation_verified": True,
                  "negative_expression_fraction": float(np.mean(transformed < 0)),
                  "peak_cuda_allocated_bytes": max(base["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())}
        results.append(result)
        (folder / "completed.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        del model, training, values, transformed
        gc.collect()
        torch.cuda.empty_cache()
    (output / "completed.json").write_text(json.dumps(
        {"commit": commit, "job_id": os.environ["SLURM_JOB_ID"], "folds": results, "scope": config["scope"]}, indent=2))


if __name__ == "__main__":
    main()
