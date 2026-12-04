"""Package only the unmodified author core after full publisher archive verification."""
import argparse
import json
from pathlib import Path
from emfm.models.author_emixed import make_emixed_core_transport


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-directory',type=Path,default=Path('cache/emixed-audit'))
    p.add_argument('--manifest',type=Path,default=Path('configs/emixed-source-v1.json'))
    p.add_argument('--output-directory',type=Path,default=Path('cache/emixed-audit'));args=p.parse_args()
    print(json.dumps(make_emixed_core_transport(args.archive_directory,args.manifest,args.output_directory),indent=2))


if __name__=='__main__':main()
