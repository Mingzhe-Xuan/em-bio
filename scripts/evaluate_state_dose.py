"""CPU evaluation after completed, nested State dose forecasting."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real prediction evaluation requires Slurm")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    import numpy as np
    from emfm.evaluation.prediction import evaluate_gene_predictions

    config = json.loads((args.prediction_dir / "config.json").read_text())
    completed = json.loads((args.prediction_dir / "completed.json").read_text())
    if (config["scope"] != "exploratory-nested-State-ST-forecast"
            or config["commit"] != completed["commit"]):
        raise ValueError("A completed task forecast is required; smoke is not a comparator")
    data_dir = Path(config["data_dir"])
    output = Path("runs/prediction-evaluation") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    label = f"state_st_se600m_dose_{config['initialization']}"
    if config.get("condition_initialization", "zero") != "zero":
        label += "_" + config["condition_initialization"]
    if config.get("variance_calibration", "none") != "none":
        label += "_" + config["variance_calibration"]
    for fold in completed["folds"]:
        name = f"{fold['drug']}_{fold['dose_encoded']:g}"
        if not fold["checkpoint_replay_verified"]:
            raise ValueError("Final task checkpoint replay was not verified")
        with np.load(data_dir / name / "outer_train.npz", allow_pickle=False) as handle:
            training = {key: handle[key] for key in handle.files if key != "embeddings"}
        with np.load(data_dir / name / "outer_evaluation.npz", allow_pickle=False) as handle:
            query = {key: handle[key] for key in handle.files}
        with np.load(args.prediction_dir / name / "predictions.npz", allow_pickle=False) as handle:
            metrics = evaluate_gene_predictions(handle["genes"], handle["feature_symbols"], training, query,
                                                seed=config["seed"])
        row = {"drug": fold["drug"], "dose_encoded": fold["dose_encoded"],
               "model": label,
               "condition_initialization": config.get("condition_initialization", "zero"),
               "variance_calibration": config.get("variance_calibration", "none"),
               "train_cells": len(training["genes"]), "test_cells": len(query["genes"]),
               "selected": fold["selected"], "total_fold_seconds": fold["total_fold_seconds"],
               "prediction_seconds_three_draws": fold["prediction_seconds_three_draws"],
               "peak_cuda_allocated_bytes": fold["peak_cuda_allocated_bytes"], **metrics}
        rows.append(row)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
    provenance = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "job_id": os.environ["SLURM_JOB_ID"], "prediction_commit": config["commit"],
                  "prediction_dir": str(args.prediction_dir), "data_dir": str(data_dir),
                  "cases": len(rows), "scope": "Exploratory forecast metrics; no noninferiority/biological CI claim"}
    (output / "completed.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
