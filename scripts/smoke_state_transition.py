"""Check strict published ST loading and native forward/backward on one GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("ST smoke requires a Slurm GPU allocation")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    import torch
    from emfm.models.state_transition import load_state_transition

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA device is required")
    output = Path("runs/state") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    model, hp, loading = load_state_transition("models/state-st-se-tahoe",
        "cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src",
        "configs/state-st-se-tahoe-assets.json")
    (output / "loading.json").write_text(json.dumps(loading, indent=2), encoding="utf-8")
    cells = 32
    control = torch.randn(cells, model.input_dim, device="cuda")
    condition = torch.zeros(cells, model.pert_dim, device="cuda")
    condition[:, 0] = 1
    batch = {"ctrl_cell_emb": control, "pert_emb": condition,
             "batch": torch.zeros(cells, dtype=torch.long, device="cuda")}
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(batch, padded=False)
        genes = model.gene_decoder(pred)
        target = torch.randn_like(pred).reshape(1, cells, model.output_dim)
        loss = model._compute_distribution_loss(pred.reshape_as(target), target).mean()
        loss = loss + model._compute_distribution_loss(
            genes.reshape(1, cells, hp["gene_dim"]), torch.rand_like(genes).reshape(1, cells, hp["gene_dim"])).mean()
    if pred.shape != (cells, hp["output_dim"]) or genes.shape != (cells, hp["gene_dim"]):
        raise ValueError("Native ST forward shapes differ from saved contract")
    if not torch.isfinite(pred).all() or not torch.isfinite(genes).all() or not torch.isfinite(loss):
        raise ValueError("Nonfinite native forward/loss")
    loss.backward()
    grads = [p.grad for p in model.transformer_backbone.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g) for g in grads):
        raise ValueError("Backbone gradients are missing, nonfinite or all zero")
    torch.cuda.synchronize()
    result = {"job_id": os.environ["SLURM_JOB_ID"],
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "native_output_shape": list(pred.shape), "gene_output_shape": list(genes.shape),
              "finite_nonzero_backbone_gradients": True, "synthetic_loss": float(loss.detach()),
              "forward_backward_seconds": time.perf_counter() - started,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "scope": "Synthetic forward/backward only; no drug-dose prediction or accuracy comparison"}
    (output / "completed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
