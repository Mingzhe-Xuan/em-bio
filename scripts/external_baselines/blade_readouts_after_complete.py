"""Slurm-only continuation of the original full BLADE diagnostic replay."""
import argparse,json,os,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','input-status','parent','parent-status','audit','audit-status','storage-root']:
        p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','parent-source','parent-job',
                 'audit-source','audit-manifest-sha256','expected-source','run-id']:
        p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Complete BLADE replay adoption requires Slurm and exact source')
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.completion import complete_blade_replay
    index,_=validated_bundle(a.input,a.input_status,a.input_source,a.input_manifest_sha256)
    proof=complete_blade_replay(a.parent,a.parent_status,index,job_id=a.parent_job,
                              source=a.parent_source,input_manifest=a.input_manifest_sha256)
    print('COMPLETE_BLADE_REPLAY_PROOF',json.dumps(proof),flush=True)
    command=[sys.executable,str(Path(__file__).with_name('blade_readouts.py'))]
    for name,value in vars(a).items():
        if name!='parent_job':command.extend(['--'+name.replace('_','-'),str(value)])
    command.extend(['--parent-manifest-sha256',proof['manifest_sha256']])
    subprocess.run(command,check=True)


if __name__=='__main__':main()
