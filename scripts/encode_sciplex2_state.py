"""Export native pretrained State SE embeddings; this is not a perturbation predictor."""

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
    parser.add_argument("--model-dir", type=Path, default=Path("models/state-se100m"))
    parser.add_argument("--state-source", type=Path,
                        default=Path("cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"))
    parser.add_argument("--asset-manifest", type=Path, default=Path("configs/state-se100m-assets.json"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("State encoding requires a Slurm GPU allocation")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    if args.batch_size < 1 or (args.max_cells is not None and args.max_cells < 1):
        parser.error("Batch size and maximum cells must be positive")
    import anndata
    import numpy as np
    import torch
    from emfm.data.sciplex2 import recover_metadata, read_observations
    from emfm.models.state_embedding import load_state_embedding
    from emfm.data.download import sha256_file
    from emfm.adapters.genes import resolve_gene_symbols

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA device is required")
    output = Path("runs/state") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(commit=commit, job_id=os.environ["SLURM_JOB_ID"],
                  scope="Native pretrained embeddings only; no perturbation prediction or FM accuracy comparison")
    config["data_sha256"] = sha256_file(args.data)
    if config["data_sha256"] != "0adabca03632ac9421a769fc9eaa4178447d4d572f4c2c54e4fde93a81acde67":
        raise ValueError("Input dataset differs from the audited count matrix")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    before = time.perf_counter()
    inferer, loading = load_state_embedding(args.model_dir, args.state_source, args.asset_manifest)
    (output / "loading.json").write_text(json.dumps(loading, indent=2), encoding="utf-8")
    records, _ = recover_metadata(args.data, args.sample_manifest)
    observations = read_observations(args.data)
    adata = anndata.read_h5ad(args.data)
    if list(adata.obs_names) != [r["cell_id"] for r in records] or len(records) != len(observations):
        raise ValueError("Input observation identity/order mismatch")
    accepted = [i for i, (r, o) in enumerate(zip(records, observations, strict=True))
                if r["accepted"] and o["ncounts"] >= 500 and o["ngenes"] >= 500 and o["percent_mito"] <= 20]
    if args.max_cells is not None:
        accepted = accepted[:args.max_cells]
    adata = adata[accepted].copy()
    symbol_column = adata.var["gene_symbol"].tolist() if "gene_symbol" in adata.var else None
    symbols = resolve_gene_symbols(adata.var_names, index_name=adata.var_names.name, column=symbol_column)
    adata.var_names = np.asarray(symbols, dtype=str)
    mapped_mask = np.asarray([g in inferer.protein_embeds for g in symbols])
    mapped = int(mapped_mask.sum())
    if mapped == 0:
        raise ValueError("No exact gene symbols match the native vocabulary")
    total_umis = float(adata.X.sum(dtype=np.float64))
    mapped_umis = float(adata.X[:, mapped_mask].sum(dtype=np.float64))
    inferer._vci_conf.model.batch_size = args.batch_size
    from state.emb.data import create_dataloader
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loader = create_dataloader(inferer._vci_conf, workers=1, adata=adata, adata_name="sciplex2",
                              shape_dict={"sciplex2": adata.shape}, shuffle=False,
                              protein_embeds=inferer.protein_embeds, precision=torch.bfloat16,
                              gene_column="gene_symbol")
    arrays, position = [], 0
    torch.cuda.synchronize()
    encode_started = time.perf_counter()
    for batch in loader:
        indices = batch[3].numpy()
        if not np.array_equal(indices, np.arange(position, position + len(indices))):
            raise ValueError("Native dataloader changed cell order")
        emb, ds_emb = next(inferer.encode([batch]))
        values = np.concatenate([emb, ds_emb], axis=1).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite native embeddings")
        arrays.append(values)
        position += len(indices)
        if position % 256 == 0:
            print(f"encoded_cells={position}/{len(adata)}", flush=True)
    torch.cuda.synchronize()
    encoding_seconds = time.perf_counter() - encode_started
    embeddings = np.concatenate(arrays)
    expected_width = int(inferer.model.cfg.model.output_dim) + int(inferer.model.z_dim_ds)
    if embeddings.shape != (len(adata), expected_width):
        raise ValueError("Unexpected native State embedding shape")
    artifact_started = time.perf_counter()
    np.savez_compressed(output / "embeddings.npz", embeddings=embeddings,
                        original_row_indices=np.asarray(accepted, dtype=np.int64),
                        cell_ids=np.asarray(adata.obs_names, dtype=str))
    result = {"commit": commit, "job_id": os.environ["SLURM_JOB_ID"], "cells": len(adata),
              "embedding_dimensions": expected_width, "source_genes": adata.n_vars,
              "exact_mapped_genes": mapped, "encoding_seconds": encoding_seconds,
              "gene_symbol_source": "var_column" if symbol_column is not None else "declared_var_index",
              "source_umis": total_umis, "exact_mapped_umis": mapped_umis,
              "exact_mapped_umi_fraction": mapped_umis / total_umis,
              "artifact_seconds": time.perf_counter() - artifact_started,
              "total_seconds_including_loading": time.perf_counter() - before,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "native_preprocessing": True, "unreviewed_aliases_applied": False,
              "scope": config["scope"]}
    (output / "completed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
