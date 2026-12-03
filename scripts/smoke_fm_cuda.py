"""Verify allocated Blackwell CUDA kernels before running pretrained models."""

import json
import os
from pathlib import Path
import time


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("CUDA verification requires a Slurm GPU allocation")
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    if torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("Unexpected Torch/CUDA build")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA device is required")
    capability = torch.cuda.get_device_capability(0)
    if capability != (12, 0):
        raise RuntimeError(f"Expected RTX 5090 sm_120, got {capability}")
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    b = a @ a.T
    if not torch.isfinite(b).all():
        raise RuntimeError("BF16 GEMM produced nonfinite values")
    q, k, v = [torch.randn(2, 2, 16, 32) for _ in range(3)]
    reference = scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    actual = scaled_dot_product_attention(*(x.cuda().to(torch.bfloat16) for x in (q, k, v)), dropout_p=0.0)
    error = float((reference - actual.cpu().float()).abs().max())
    if not torch.isfinite(actual).all() or error > 0.04:
        raise RuntimeError(f"BF16 SDPA disagrees with FP32 reference: {error}")
    large = torch.randn(2, 16, 512, 64, device="cuda", dtype=torch.bfloat16)
    output = scaled_dot_product_attention(large, large, large, dropout_p=0.0)
    if not torch.isfinite(output).all():
        raise RuntimeError("SE-sized attention smoke produced nonfinite output")
    torch.cuda.synchronize()
    result = {"job_id": job_id, "torch": torch.__version__, "cuda_build": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "compute_capability": list(capability),
              "compiled_architectures": torch.cuda.get_arch_list(), "seconds": time.perf_counter() - started,
              "sdpa_max_abs_error": error, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "scope": "BF16 GEMM/SDPA only; no pretrained model or accuracy claim"}
    Path(f"logs/fm-cuda-smoke-{job_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
