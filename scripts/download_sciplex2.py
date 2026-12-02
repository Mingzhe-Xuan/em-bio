"""Resume the public H5AD without restarting a long transfer from byte zero."""

import argparse
from pathlib import Path

from emfm.data.download import download_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/sciplex2/raw/srivatsan_2020_sciplex2.h5ad"))
    args = parser.parse_args()
    download_file("https://exampledata.scverse.org/pertpy/srivatsan_2020_sciplex2.h5ad",
                  args.output, 145178504,
                  "0adabca03632ac9421a769fc9eaa4178447d4d572f4c2c54e4fde93a81acde67",
                  progress=lambda message: print(message, flush=True))


if __name__ == "__main__":
    main()
