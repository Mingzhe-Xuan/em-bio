"""Recover source-defined sci-Plex2 identities and explicit hash-QC decisions."""

import argparse
import json
from pathlib import Path

from emfm.data.sciplex2 import recover_metadata, write_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/sciplex2/sources/hashSampleSheet.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/sciplex2/metadata"))
    args = parser.parse_args()
    records, summary = recover_metadata(args.data, args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    write_metadata(records, args.output / "identity_qc.csv")
    (args.output / "identity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    concise = {key: value for key, value in summary.items() if key != "stratum_counts"}
    print(json.dumps(concise, indent=2))


if __name__ == "__main__":
    main()
