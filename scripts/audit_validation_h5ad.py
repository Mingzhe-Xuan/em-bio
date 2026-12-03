"""Full publisher/file integrity gate followed by Slurm H5AD storage audit."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--download-record", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real H5AD matrix audit requires Slurm")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a directory basename")
    from emfm.data.h5ad_audit import audit_h5ad

    execution_commit = os.environ.get("EMFM_JOB_SOURCE_COMMIT") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    started = time.perf_counter()
    asset = json.loads(Path("configs/external-validation-data.json").read_text())["datasets"][args.dataset]
    record = json.loads(args.download_record.read_text())
    expected = Path("data/external-validation") / args.dataset / asset["filename"]
    if (record["dataset"] != args.dataset or Path(record["path"]) != expected
            or not record["publisher_full_file_checksum_verified"]
            or record["publisher_md5"] != asset["publisher_md5"] or record["size"] != asset["size"]):
        raise ValueError("Exact completed dataset download record required")
    job = json.loads(Path(f"logs/job-{record['job_id']}-status.json").read_text())
    if job["exit_code"] != 0 or job["source_commit"] != record["commit"]:
        raise ValueError("Independent successful download exit/source required")
    if expected.stat().st_size != asset["size"]:
        raise ValueError("Published complete length differs")
    md5, sha = hashlib.md5(), hashlib.sha256()
    with expected.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            md5.update(block)
            sha.update(block)
    if md5.hexdigest() != asset["publisher_md5"] or sha.hexdigest() != record["observed_sha256_not_publisher_signature"]:
        raise ValueError("Full publisher MD5 / completed download SHA integrity failed")
    output = Path("runs/validation-data-audit") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    audit = audit_h5ad(expected)
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    result = {"dataset": args.dataset, "commit": execution_commit,
              "job_id": os.environ["SLURM_JOB_ID"], "download_job_id": record["job_id"],
              "download_execution_commit": job["source_commit"],
              "publisher_md5": md5.hexdigest(), "observed_sha256": sha.hexdigest(),
              "shape": audit["shape"], "nonnegative_integer_values": audit["nonnegative_integer_values"],
              "raw_count_provenance_verified": False,
              "canonical_sparse_format": audit["canonical_sparse_format"],
              "seconds": time.perf_counter() - started, "scope": audit["scope"]}
    (output / "completed.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
