"""Prepare nested held-dose prediction data without exporting query embeddings."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sciplex2/raw/srivatsan_2020_sciplex2.h5ad"))
    parser.add_argument("--sample-manifest", type=Path, default=Path("data/sciplex2/sources/hashSampleSheet.txt"))
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--expected-width", type=int, default=2058)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--drugs", nargs="+", choices=("Dex", "Nutlin", "SAHA", "BMS"),
                        default=["Dex", "Nutlin", "SAHA", "BMS"])
    parser.add_argument("--doses", nargs="+", type=float, default=[1., 10.])
    parser.add_argument("--validation-dose", type=float, default=5.)
    parser.add_argument("--genes", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=10)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real task preparation requires Slurm")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    if args.validation_dose <= 0 or any(d <= 0 or d == args.validation_dose for d in args.doses):
        parser.error("Positive, distinct outer and validation doses are required")
    import h5py
    import numpy as np
    from scipy.sparse import csr_matrix
    from emfm.data.download import sha256_file
    from emfm.data.sciplex2 import recover_metadata, read_observations
    from emfm.data.splits import dose_holdout
    from emfm.data.prediction_task import validate_embedding_alignment, make_prediction_payload

    started = time.perf_counter()
    data_hash = sha256_file(args.data)
    if data_hash != "0adabca03632ac9421a769fc9eaa4178447d4d572f4c2c54e4fde93a81acde67":
        raise ValueError("Count matrix differs from the audited source")
    config = json.loads((args.embedding_dir / "config.json").read_text())
    completed = json.loads((args.embedding_dir / "completed.json").read_text())
    loading = json.loads((args.embedding_dir / "loading.json").read_text())
    if (config["data_sha256"] != data_hash or config["commit"] != completed["commit"]
            or not loading["strict_state_dict_loaded"]):
        raise ValueError("Embedding provenance is incomplete or inconsistent")
    records, _ = recover_metadata(args.data, args.sample_manifest)
    observations = read_observations(args.data)
    if [r["cell_id"] for r in records] != [r["cell_id"] for r in observations]:
        raise ValueError("Observation identity mismatch")
    for r, o in zip(records, observations, strict=True):
        r["accepted"] = bool(r["accepted"] and o["ncounts"] >= 500 and o["ngenes"] >= 500
                             and o["percent_mito"] <= 20)
    accepted = [i for i, r in enumerate(records) if r["accepted"]]
    with np.load(args.embedding_dir / "embeddings.npz", allow_pickle=False) as handle:
        embeddings = handle["embeddings"]
        lookup = validate_embedding_alignment(embeddings, handle["original_row_indices"],
                                             handle["cell_ids"], accepted, records, args.expected_width)
    if completed["cells"] != len(accepted) or completed["embedding_dimensions"] != args.expected_width:
        raise ValueError("Embedding completion dimensions differ")
    with h5py.File(args.data, "r") as handle:
        x = handle["X"]
        counts = csr_matrix((x["data"][()], x["indices"][()], x["indptr"][()]), shape=tuple(x.attrs["shape"]))
        symbols = np.asarray([x.decode() if isinstance(x, bytes) else x for x in handle["var/gene_symbol"][()]], dtype=str)
    output = Path("runs/prediction-data") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update(commit=commit, job_id=os.environ["SLURM_JOB_ID"], data_sha256=data_hash,
                    embedding_sha256=sha256_file(args.embedding_dir / "embeddings.npz"),
                    embedding_repository=loading["repository"], embedding_revision=loading["revision"],
                    scope="Nested training-only payloads; no query embeddings exported; no predictions yet")
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    folds = []
    for drug in args.drugs:
        for dose in args.doses:
            outer_train, test = dose_holdout(records, drug, dose)
            inner_train = np.asarray([i for i in outer_train if records[i]["dose_encoded"] != args.validation_dose])
            validation = np.asarray([i for i in outer_train if records[i]["dose_encoded"] == args.validation_dose])
            folder = output / f"{drug}_{dose:g}"
            folder.mkdir()
            for stage, train_rows, query_rows in [("inner", inner_train, validation), ("outer", outer_train, test)]:
                train, query = make_prediction_payload(counts, embeddings, lookup, records, train_rows, query_rows,
                                                       genes=args.genes, dimensions=args.dimensions)
                train["feature_symbols"] = symbols[train["feature_indices"]]
                np.savez_compressed(folder / f"{stage}_train.npz", **train)
                np.savez_compressed(folder / f"{stage}_evaluation.npz", **query)
                folds.append({"drug": drug, "outer_dose": dose, "stage": stage,
                              "train_cells": len(train_rows), "evaluation_cells": len(query_rows),
                              "genes": train["genes"].shape[1]})
    result = {"commit": commit, "job_id": os.environ["SLURM_JOB_ID"], "splits": folds,
              "seconds": time.perf_counter() - started, "scope": metadata["scope"]}
    (output / "completed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
