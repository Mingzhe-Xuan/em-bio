"""Read publisher-pinned ST checkpoint structure without executing stored objects."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def summarize_checkpoint(checkpoint):
    import torch

    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("Expected a Lightning checkpoint with a state_dict")
    state = checkpoint["state_dict"]
    if not state or any(not isinstance(k, str) or not isinstance(v, torch.Tensor)
                        for k, v in state.items()):
        raise ValueError("Every state_dict entry must be a named tensor")
    parameters = checkpoint.get("hyper_parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("Unexpected checkpoint hyper_parameters container")
    dimensions = {name: parameters.get(name) for name in
                  ("input_dim", "output_dim", "hidden_dim", "pert_dim", "batch_dim", "gene_dim")}
    for name, value in dimensions.items():
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise ValueError(f"Invalid checkpoint dimension: {name}")
    shapes = {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                    "elements": value.numel()} for key, value in state.items()}
    return {"checkpoint_keys": sorted(checkpoint), "dimensions": dimensions,
            "gene_names_count": len(parameters.get("gene_names", [])),
            "hyperparameter_keys": sorted(parameters), "state_dict_tensors": len(state),
            "serialized_tensor_elements": sum(v.numel() for v in state.values()),
            "tensor_shapes": shapes,
            "scope": "Read-only checkpoint contract; no native model loading or predictions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/state-st-se-tahoe"))
    parser.add_argument("--asset-manifest", type=Path,
                        default=Path("configs/state-st-se-tahoe-assets.json"))
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        parser.error("Checkpoint audit requires a Slurm CPU allocation")
    import torch
    from emfm.data.download import sha256_file

    manifest = json.loads(args.asset_manifest.read_text(encoding="utf-8"))
    for asset in manifest["assets"]:
        path = args.model_dir / asset["filename"]
        if path.stat().st_size != asset["size"] or sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Asset integrity failure: {asset['filename']}")
    checkpoint = torch.load(args.model_dir / "final.ckpt", map_location="cpu", weights_only=True)
    result = summarize_checkpoint(checkpoint)
    result.update(job_id=job, torch=torch.__version__, repository=manifest["repository"],
                  revision=manifest["revision"],
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    output = Path("logs") / f"state-st-checkpoint-{job}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "tensor_shapes"}), flush=True)


if __name__ == "__main__":
    main()
