"""Read-only covariance/zero-pattern audit after independent forecast evaluation."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--evaluation-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real forecast diagnostics require Slurm")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    import numpy as np
    from emfm.data.prediction_task import project_gene_samples
    from emfm.evaluation.moments import covariance_diagnostics

    config = json.loads((args.prediction_dir / "config.json").read_text())
    completed = json.loads((args.prediction_dir / "completed.json").read_text())
    evaluation = json.loads((args.evaluation_dir / "completed.json").read_text())
    if (config["scope"] != "exploratory-nested-State-ST-forecast"
            or completed["commit"] != config["commit"]
            or evaluation["prediction_commit"] != config["commit"]
            or Path(evaluation["prediction_dir"]) != args.prediction_dir):
        raise ValueError("Completed independent evaluation of this forecast is required")
    output = Path("runs/prediction-diagnostics") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for fold in completed["folds"]:
        if not fold["checkpoint_replay_verified"]:
            raise ValueError("Checkpoint replay required")
        name = f"{fold['drug']}_{fold['dose_encoded']:g}"
        data = Path(config["data_dir"]) / name
        with np.load(data / "outer_train.npz", allow_pickle=False) as handle:
            training = {k: handle[k] for k in handle.files if k != "embeddings"}
        with np.load(data / "outer_evaluation.npz", allow_pickle=False) as handle:
            query = {k: handle[k] for k in handle.files}
        with np.load(args.prediction_dir / name / "predictions.npz", allow_pickle=False) as handle:
            predicted = handle["genes"]
            if not np.array_equal(handle["feature_symbols"], training["feature_symbols"]):
                raise ValueError("Forecast feature order differs")
        for draw, values in enumerate(predicted):
            projected = project_gene_samples(values, training)
            rows.append({"drug": fold["drug"], "dose_encoded": fold["dose_encoded"], "draw": draw,
                         "condition_initialization": config.get("condition_initialization", "zero"),
                         "variance_calibration": config.get("variance_calibration", "none"),
                         "observed_gene_zero_fraction": float(np.mean(query["genes"] == 0)),
                         "predicted_gene_zero_fraction": float(np.mean(values == 0)),
                         **covariance_diagnostics(query["pca_targets"], projected)})
    (output / "metrics.jsonl").write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in rows))
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "job_id": os.environ["SLURM_JOB_ID"], "prediction_commit": config["commit"],
              "prediction_dir": str(args.prediction_dir), "cases": len(rows),
              "scope": "Post-hoc observation-space diagnosis; not biological noise separation or adjusted predictions"}
    (output / "completed.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({**record, "diagnostics": rows}), flush=True)


if __name__ == "__main__":
    main()
