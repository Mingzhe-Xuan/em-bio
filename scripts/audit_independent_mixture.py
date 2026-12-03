"""Audit GSE220605 source identities and published composition before prediction."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest',type=Path,default=Path('configs/gse220605-source-assets.json'))
    parser.add_argument('--archive-directory',type=Path,default=Path('cache/independent-mixture-source'))
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real independent data audit requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.independent_mixture import read_expression_csv,read_soft_samples,read_published_xlsx,audit_expression
    started=time.perf_counter();manifest=json.loads(args.source_manifest.read_text())
    archive=args.archive_directory/manifest['archive_filename']
    if archive.stat().st_size!=manifest['archive_size'] or sha256_file(archive)!=manifest['archive_sha256']:
        raise ValueError('Exact independent source archive integrity required')
    payloads={}
    with zipfile.ZipFile(archive) as handle:
        if sorted(handle.namelist())!=sorted(a['filename'] for a in manifest['assets']):
            raise ValueError('Exact original source files required')
        for asset in manifest['assets']:
            payload=handle.read(asset['filename'])
            if len(payload)!=asset['size'] or hashlib.sha256(payload).hexdigest()!=asset['sha256']:
                raise ValueError('Independent source member integrity failed')
            payloads[asset['filename']]=payload
    output=Path('runs/independent-audit')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    commit=os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    config={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
            'source_manifest_sha256':sha256_file(args.source_manifest),'manifest':manifest}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    metadata=read_soft_samples(payloads['GSE220605_family.soft.gz'])
    truth=read_published_xlsx(payloads['13059_2023_3016_MOESM2_ESM.xlsx'])
    (output/'source_metadata.json').write_text(json.dumps(metadata,indent=2))
    (output/'published_composition_table.json').write_text(json.dumps(truth,indent=2))
    genes,samples,values=read_expression_csv(payloads['GSE220605_DataMatrix_Mixture_CellLines_Bulk_RNA-seq.csv.gz'])
    audit=audit_expression(genes,samples,values,metadata)
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    np.savez_compressed(output/'expression.npz',values=values,gene_ids=genes,sample_ids=samples)
    artifacts={p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.iterdir() if p.name!='config.json'}
    done={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'seconds':time.perf_counter()-started,
        'scope':'Identity/unit/truth audit only; no prediction, no claim that raw UMI likelihood or cell fractions match input units'}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps({'audit':audit,'completed':done}),flush=True)


if __name__=='__main__':main()
