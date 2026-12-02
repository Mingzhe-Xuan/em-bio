"""Resume the public H5AD without restarting a long transfer from byte zero."""

import argparse
from functools import partial
from pathlib import Path

from emfm.data.download import curl_chunk, download_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/sciplex2/raw/srivatsan_2020_sciplex2.h5ad"))
    parser.add_argument("--chunk-mib", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--limit-rate", choices=["64k", "128k", "256k", "512k", "1m"], default="128k")
    args = parser.parse_args()
    download_file("https://exampledata.scverse.org/pertpy/srivatsan_2020_sciplex2.h5ad",
                  args.output, 145178504,
                  "0adabca03632ac9421a769fc9eaa4178447d4d572f4c2c54e4fde93a81acde67",
                  chunk_bytes=args.chunk_mib * 2**20,
                  fetch=partial(curl_chunk, limit_rate=args.limit_rate),
                  progress=lambda message: print(message, flush=True))


if __name__ == "__main__":
    main()
