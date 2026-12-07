"""Slurm integration check of immutable imports and canonical output ownership."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-source',required=True);p.add_argument('--run-id',required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Source snapshot check requires Slurm and exact source')
    from emfm.evaluation.external_baselines import io
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    source=Path(os.environ['EMFM_SOURCE_DIRECTORY']).resolve()
    if not Path(io.__file__).resolve().is_relative_to(source) or not Path(__file__).resolve().is_relative_to(source):raise ValueError('Exact exported source imports required')
    output,storage=persistent_task_output(Path.cwd(),Path('/data/users/xmz/em-bio'),'external-baseline-resources',a.run_id,estimated_output_bytes=2**20,scratch_bytes=64*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'exported_source_used':True,'canonical_workspace_valid':True,'storage':storage}
    (output/'completed.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
