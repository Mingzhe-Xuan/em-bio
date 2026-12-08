"""Derive opaque library payloads from a fully verified official package."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from emfm.infrastructure.driver_assets.resources import derive
    spec=json.loads((Path(__file__).resolve().parents[2]/'configs/external-cuda-native-runtime-v1.json').read_text())
    record=derive(a.package,a.output,spec)
    print(json.dumps({'parent_package_sha256':record['parent']['sha256'],'assets':record['files'],
        'child_hashes_independently_published':False,'model_or_biological_data_processed':False}),flush=True)


if __name__=='__main__':main()
