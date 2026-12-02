"""Download small, versioned primary sources for metadata recovery."""

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


FILES = (
    "small_screen/hashSampleSheet.txt",
    "small_screen/Notebook_1_small_screen_analysis.R",
    "small_screen/sciPlex2_CTG_results.csv",
)


def read_public(url: str, limit: int = 2**20) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "emfm-metadata-audit/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Public metadata resource exceeded {limit} bytes: {url}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sciplex2/sources"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    api_url = "https://api.github.com/repos/cole-trapnell-lab/sci-plex/commits/master"
    commit = json.loads(read_public(api_url))["sha"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Unexpected GitHub commit identifier")
    entries = []
    for relative in FILES:
        url = f"https://raw.githubusercontent.com/cole-trapnell-lab/sci-plex/{commit}/{relative}"
        payload = read_public(url)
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
