"""Reject generated artifacts and >=10 MiB blobs reachable from a publish ref."""

import argparse
import json
import subprocess


GENERATED_ROOTS = {"tmp", "data", "models", "runs", "results", "logs", "cache", ".venv", ".cache"}
GENERATED_SUFFIXES = (".h5ad", ".h5mu", ".rds", ".ckpt", ".safetensors", ".pt", ".pth", ".log")


def git(*args, payload=None):
    return subprocess.run(["git", *args], input=payload, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=True).stdout


def inspect(ref="HEAD"):
    records = git("ls-tree", "-r", "-l", "-z", ref).split(b"\0")
    artifacts = []
    for record in records:
        if not record:
            continue
        _, path_bytes = record.split(b"\t", 1)
        path = path_bytes.decode("utf-8")
        if path.split("/", 1)[0] in GENERATED_ROOTS or path.lower().endswith(GENERATED_SUFFIXES):
            artifacts.append(path)
    objects = [line.split(b" ", 1)[0] for line in git("rev-list", "--objects", ref).splitlines()]
    metadata = git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                   payload=b"\n".join(objects) + b"\n")
    large = []
    for line in metadata.decode("ascii").splitlines():
        object_id, kind, size = line.split()
        if kind == "blob" and int(size) >= 10 * 2**20:
            large.append({"object": object_id, "bytes": int(size)})
    return {"ref": ref, "generated_paths": artifacts, "large_reachable_blobs": large,
            "passed": not artifacts and not large}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    args = parser.parse_args()
    report = inspect(args.ref)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
