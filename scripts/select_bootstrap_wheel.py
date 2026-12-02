"""Select pinned bootstrap packages' Python 3 universal wheels from PyPI JSON."""

import json
import sys
from pathlib import PurePosixPath


def select_wheel(metadata):
    for candidate in metadata["urls"]:
        filename = candidate["filename"]
        if candidate["packagetype"] != "bdist_wheel" or not filename.endswith("-py3-none-any.whl"):
            continue
        if PurePosixPath(filename).name != filename or "\\" in filename:
            raise ValueError("Unsafe wheel filename")
        digest = candidate["digests"]["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid published SHA-256")
        if not candidate["url"].startswith("https://files.pythonhosted.org/"):
            raise ValueError("Unexpected wheel host")
        return filename, candidate["url"], digest
    raise ValueError("No Python 3 universal bootstrap wheel in release")


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        print(*select_wheel(json.load(handle)))
