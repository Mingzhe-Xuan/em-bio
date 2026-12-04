"""Inspect all original CellBench platform-transfer roles in Slurm without fitting."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-counts-pilot-v1.json'))
    parser.add_argument('--run-id',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real source design audit requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    from emfm.data.cellbench_task import load_cellbench_cache
    from emfm.data.cross_platform import audit_platform_design
    from emfm.data.download import sha256_file
    started=perf_counter();plan=json.loads(args.protocol.read_text())
    data,source_config,source_done=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
    if source_config['author_git_commit']!=plan['source_design']['author_commit']:
        raise ValueError('Original source design revision required')
    report=audit_platform_design(data,plan)
    output=Path('runs/data-audits')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'protocol_sha256':sha256_file(args.protocol),'source_config_sha256':source_done['config_sha256'],
        'scope':report['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    (output/'audit.json').write_text(json.dumps(report,indent=2))
    done={**config,'config_sha256':sha256_file(output/'config.json'),'benchmark_frozen':False,
        'artifacts':{'audit.json':{'size':(output/'audit.json').stat().st_size,'sha256':sha256_file(output/'audit.json')}},
        'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
