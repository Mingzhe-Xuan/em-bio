"""Login-safe bounded byte staging; no whole-source hashing or matrix parsing."""
import argparse
import functools
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/rna-age-data-probe-v1.json'))
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--byte-budget',type=int,default=16*2**20)
    parser.add_argument('--socks-proxy',required=True);parser.add_argument('--http-proxy',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!=args.expected_source:raise ValueError('Exact pulled source required')
    from emfm.infrastructure.persistent_workspace import validated_persistent_root
    from emfm.data.rna_age.staging import stage_assets,fetch_range
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    if plan['dataset_namespace']!='rna-age-probe-v1' or shutil.disk_usage(root).free<16*2**30:raise ValueError('Owned namespace and data reserve required')
    namespace=root/'datasets'/plan['dataset_namespace']
    result=stage_assets(namespace,plan['assets'],chunk_bytes=plan['chunk_bytes'],byte_budget=args.byte_budget,
        fetch=functools.partial(fetch_range,socks_proxy=args.socks_proxy,http_proxy=args.http_proxy))
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
