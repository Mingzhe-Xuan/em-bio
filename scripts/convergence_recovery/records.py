"""Validate original records and seal isolated recovery outputs."""

import json
import os
from pathlib import Path

from emfm.data.download import sha256_file
from emfm.infrastructure.persistent_workspace import persistent_task_output


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda value: value.tolist()) + "\n")


def check_file(path, seal):
    if path.stat().st_size != seal["size"] or sha256_file(path) != seal["sha256"]:
        raise ValueError(f"Original artifact failed its seal: {path}")
    return path


def original(pin):
    directory = Path(pin["directory"])
    path = directory / "completed.json"
    manifest = read(path)
    if (sha256_file(path) != pin["manifest_sha256"] or not manifest["complete"]
            or manifest["source_commit"] != pin["source"]):
        raise ValueError(f"Original producer does not match its seal: {path}")
    job_id = pin.get("job_id", Path(pin.get("status", "job-unknown-status.json")).name.split("-")[1])
    status_path = Path("logs") / f"job-{job_id}-status.json"
    terminal = read(status_path)
    if (job_id != manifest["job_id"] or terminal["job_id"] != job_id
            or terminal["source_commit"] != pin["source"] or terminal["exit_code"] != 0):
        raise ValueError(f"Original producer must have a matching successful receipt: {path}")
    if "status_sha256" in pin and sha256_file(status_path) != pin["status_sha256"]:
        raise ValueError(f"Original receipt failed its seal: {status_path}")
    return directory, manifest


def setup(args):
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("EMFM_JOB_SOURCE_COMMIT") != args.expected_source:
        raise ValueError("Run actual recovery with the exact submitted source in Slurm")
    return persistent_task_output(Path.cwd(), args.storage_root, "convergence-recovery",
                                  args.run_id, estimated_output_bytes=32 * 2**20)


def seal(directory, metadata):
    artifacts = {str(path.relative_to(directory)): {"size": path.stat().st_size,
                 "sha256": sha256_file(path)} for path in sorted(directory.rglob("*"))
                 if path.is_file() and path != directory / "completed.json"}
    write(directory / "completed.json", {**metadata, "complete": True,
          "job_id": os.environ["SLURM_JOB_ID"], "source_commit": os.environ["EMFM_JOB_SOURCE_COMMIT"],
          "artifacts": artifacts})
