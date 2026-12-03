"""Publisher-checked, resumable external data download inside Slurm."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/external-validation-data.json"))
    parser.add_argument("--chunk-mib", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--transport", choices=("publisher", "scverse"), default="publisher")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Real external-data acquisition requires Slurm")
    from emfm.data.download import download_file, curl_chunk, sha256_file

    registry = json.loads(args.manifest.read_text())
    if args.dataset not in registry["datasets"] or Path(args.dataset).name != args.dataset:
        parser.error("Unknown fixed dataset key")
    asset = registry["datasets"][args.dataset]
    if (not asset["url"].startswith(f"https://zenodo.org/records/{asset['record']}/files/")
            or Path(asset["filename"]).name != asset["filename"]):
        raise ValueError("Unsafe or inconsistent publisher data identity")
    url = asset["url"]
    if args.transport == "scverse":
        url = asset.get("transport_urls", {}).get("scverse", "")
        if not url.startswith("https://exampledata.scverse.org/pertpy/"):
            raise ValueError("No registered official scverse transport for this fixed dataset")
    execution_commit = os.environ.get("EMFM_JOB_SOURCE_COMMIT") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    started = time.perf_counter()
    path = Path("data/external-validation") / args.dataset / asset["filename"]
    artifact_preexisted = path.is_file()
    prefix = path.with_suffix(path.suffix + ".partial")
    resume_start_bytes = prefix.stat().st_size if prefix.exists() else 0
    download_file(url, path, asset["size"], asset.get("observed_reference_sha256"),
                  chunk_bytes=args.chunk_mib * 2**20, expected_md5=asset["publisher_md5"],
                  fetch=partial(curl_chunk, direct=True), progress=lambda x: print(x, flush=True))
    result = {"dataset": args.dataset, "job_id": os.environ["SLURM_JOB_ID"],
              "commit": execution_commit, "provenance_version": 2,
              "existing_complete_file_revalidated": artifact_preexisted,
              "resume_start_bytes": resume_start_bytes,
              "publisher_metadata_url": asset["metadata_url"], "source_url": asset["url"],
              "transport": args.transport, "transport_url": url,
              "path": str(path), "size": path.stat().st_size, "publisher_md5": asset["publisher_md5"],
              "observed_sha256_not_publisher_signature": sha256_file(path),
              "publisher_full_file_checksum_verified": True,
              "seconds_including_integrity": time.perf_counter() - started,
              "scope": "Full data-file integrity only; matrix and biological identity audit still required"}
    Path(f"logs/validation-data-{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
