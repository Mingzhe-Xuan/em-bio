"""Audit and cache source-verified RNA mixture count/fraction axes in Slurm."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources-record', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('configs/cellbench-source-assets.json'))
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real count processing requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.cellbench import read_cellbench_pair

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    manifest = json.loads(args.manifest.read_text())
    sources = json.loads(args.sources_record.read_text())
    status = json.loads(Path(f"logs/job-{sources['job_id']}-status.json").read_text())
    if (status['exit_code'] != 0 or status['source_commit'] != sources['commit']
            or sources['manifest_sha256'] != sha256_file(args.manifest)):
        raise ValueError('Independent successful source acquisition and exact manifest required')
    expected = {f'RNAmix_{tech}.{kind}.csv.gz' for tech in ('celseq2','sortseq') for kind in ('count','metadata')}
    if {a['filename'] for a in manifest['assets']} != expected or len(manifest['assets']) != 4:
        raise ValueError('Exactly the four pinned author RNA mixture CSV files required')
    base = Path(sources['output'])
    for asset in manifest['assets']:
        path = base / asset['filename']
        if path.stat().st_size != asset['size'] or sha256_file(path) != asset['observed_reference_sha256']:
            raise ValueError('Source full-file integrity failed: ' + asset['filename'])
        h = hashlib.sha1(f"blob {asset['size']}\0".encode())
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(2**20),b''):h.update(block)
        if h.hexdigest() != asset['publisher_git_blob_sha1']:
            raise ValueError('Source publisher Git blob integrity failed')
    output = Path('runs/deconvolution-data') / args.run_id;output.mkdir(parents=True,exist_ok=False)
    config = {'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
              'manifest_sha256':sha256_file(args.manifest),'source_job_id':sources['job_id'],
              'author_git_commit':manifest['author_git_commit'],
              'scope':'Count/fraction axis audit only; no model or RNA mass calibration'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    summary, artifacts = {}, {}
    for tech in ('celseq2','sortseq'):
        counts,genes,ercc,fractions,valid,records,audit=read_cellbench_pair(
            base/f'RNAmix_{tech}.count.csv.gz',base/f'RNAmix_{tech}.metadata.csv.gz')
        folder=output/tech;folder.mkdir()
        sparse.save_npz(folder/'counts.npz',counts)
        np.savez_compressed(folder/'axes.npz',gene_ids=genes,ercc_mask=ercc,fractions=fractions,valid_fraction_rows=valid,
                            cell_ids=np.asarray([r['cell_id'] for r in records],dtype=str))
        with gzip.open(folder/'metadata.jsonl.gz','wt',encoding='utf-8') as handle:
            for record in records:handle.write(json.dumps(record)+'\n')
        (folder/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));summary[tech]=audit
        for name in ('counts.npz','axes.npz','metadata.jsonl.gz','audit.json'):
            path=folder/name;artifacts[str(path.relative_to(output))]={'size':path.stat().st_size,'sha256':sha256_file(path)}
    done={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
          'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,
          'datasets':{tech:{k:v for k,v in audit.items() if k!='source_metadata_inventory'} for tech,audit in summary.items()},
          'seconds':time.perf_counter()-started,'scope':config['scope']}
    (output/'completed.json').write_text(json.dumps(done,indent=2,allow_nan=False));print(json.dumps(done),flush=True)


if __name__=='__main__':
    main()
