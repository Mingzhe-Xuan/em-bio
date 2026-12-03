"""Inspect publisher-pinned task maps before drawing conclusions about transfer."""

import argparse
import json
import os
import numbers
from pathlib import Path
import pickle
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/state-st-se-metadata"))
    parser.add_argument('--terms', nargs='+', default=[
        'dexameth', 'nutlin', 'vorinostat', 'saha', 'bms345541', 'bms-345541', 'dmso', 'ethanol'])
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Published task metadata inspection requires Slurm")
    import torch
    from emfm.adapters.state_metadata import load_condition_map
    from emfm.data.download import sha256_file

    manifest = json.loads(Path("configs/state-st-se-metadata-assets.json").read_text())
    for asset in manifest["assets"]:
        path = args.model_dir / asset["filename"]
        if path.stat().st_size != asset["size"] or sha256_file(path) != asset["sha256"]:
            raise ValueError("Task metadata failed pinned publisher integrity")
    conditions = load_condition_map(args.model_dir / "pert_onehot_map.pt")
    if not isinstance(conditions, dict) or not conditions:
        raise ValueError("Expected a published perturbation mapping")
    widths, indices, candidates = set(), [], []
    terms = tuple(term.casefold() for term in args.terms)
    for label, vector in conditions.items():
        if not isinstance(label, str) or not isinstance(vector, torch.Tensor) or vector.ndim != 1:
            raise ValueError("Unexpected condition label/vector representation")
        if not torch.isfinite(vector).all() or torch.count_nonzero(vector) != 1 or vector.sum() != 1:
            raise ValueError("Released condition map is not a one-hot vector mapping")
        widths.add(len(vector))
        index = int(vector.argmax())
        indices.append(index)
        if any(term in label.casefold() for term in terms):
            candidates.append({"label": label, "onehot_index": index})
    if widths != {1138} or len(indices) != len(set(indices)):
        raise ValueError("Condition map differs from checkpoint dimensions or reuses indices")
    # This is the fixed author's metadata, after the complete publisher hash gate above.
    with (args.model_dir / "var_dims.pkl").open("rb") as handle:
        dimensions = pickle.load(handle)
    if not isinstance(dimensions, dict):
        raise ValueError("Expected the published variable-dimensions dictionary")
    summaries = {}
    for key, value in dimensions.items():
        if isinstance(value, numbers.Integral):
            summaries[key] = int(value)
        elif isinstance(value, numbers.Real):
            summaries[key] = float(value)
        elif isinstance(value, str) or value is None:
            summaries[key] = value
        else:
            summaries[key] = {"type": type(value).__name__, "length": len(value),
                              "first_five": [str(x) for x in list(value)[:5]]}
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    result = {"job_id": os.environ["SLURM_JOB_ID"], 'commit': commit,
              'search_terms': list(terms),
              'asset_manifest_sha256': sha256_file('configs/state-st-se-metadata-assets.json'),
              "repository": manifest["repository"],
              "revision": manifest["revision"], "condition_count": len(conditions),
              "condition_widths": sorted(widths), "candidate_labels_not_yet_identity_mappings": candidates,
              "variable_metadata": summaries,
              "scope": "Published metadata audit only; chemical identity/dose units and output order need verification"}
    Path(f"logs/state-task-metadata-{os.environ['SLURM_JOB_ID']}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
