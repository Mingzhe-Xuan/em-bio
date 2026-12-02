"""Download small, versioned primary sources for metadata recovery."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


FILES = (
    "small_screen/hashSampleSheet.txt",
    "small_screen/Notebook_1_small_screen_analysis.R",
    "small_screen/sciPlex2_CTG_results.csv",
)
SOURCE_COMMIT = "079639c50811dd43a206a779ab2f0199a147c98f"


def read_public(url: str, limit: int = 2**20, transport: str = "urllib") -> bytes:
    if transport == "curl":
        payload = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "40",
             "--max-filesize", str(limit), url], check=True, stdout=subprocess.PIPE).stdout
    else:
        request = urllib.request.Request(url, headers={"User-Agent": "emfm-metadata-audit/0.1"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Public metadata resource exceeded {limit} bytes: {url}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sciplex2/sources"))
    parser.add_argument("--transport", choices=["urllib", "curl"], default="urllib")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    commit = SOURCE_COMMIT
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Unexpected GitHub commit identifier")
    entries = []
    for relative in FILES:
        url = f"https://raw.githubusercontent.com/cole-trapnell-lab/sci-plex/{commit}/{relative}"
        payload = read_public(url, transport=args.transport)
        destination = args.output / Path(relative).name
        destination.write_bytes(payload)
        entries.append({"file": destination.name, "url": url, "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest()})
        print(json.dumps(entries[-1]), flush=True)
    provenance = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                  "repository": "cole-trapnell-lab/sci-plex", "commit": commit,
                  "files": entries, "checksum_scope": "Observed local hashes; not independent publisher checksums."}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
