"""Audit then retire only explicitly named completed integration-smoke checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from emfm.data.download import sha256_file

SMOKE_RUNS=(
    'st_dose_integration_20261203_v1','st_dose_prior_integration_20261203_v1',
    'st_dose_prior_trace_integration_20261203_v1','st_dose_random_trace_integration_20261203_v1',
    'sciplex3_st_smoke50_S1030_A549_100_20261203_v1',
    'sp3_pprior_dose_smoke50_A549100_20261204_v1')


def regular_task_file(root, relative):
    root=Path(root).resolve();relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Only relative task artifact paths are accepted')
    path=root/relative
    if not path.resolve().is_relative_to(root):
        raise ValueError('Artifact escaped the task root')
    for ancestor in (path,*path.parents):
        if ancestor==root:break
        if ancestor.is_symlink():raise ValueError('Symlink artifacts cannot be retired')
    if not path.is_file():raise ValueError('Existing regular task artifact required')
    return path


def candidates(root):
    root=Path(root).resolve();items=[]
    for name in SMOKE_RUNS:
        folder=root/'runs/state-dose'/name
        if not folder.exists():continue
        config_path=regular_task_file(root,(folder/'config.json').relative_to(root))
        c=json.loads(config_path.read_text())
        if c.get('scope')!='integration-smoke-only' or not c.get('steps') or max(c['steps'])>2:
            continue
        if c.get('run_id')!=name:raise ValueError('Exact named smoke run identity required')
        done_path=regular_task_file(root,(folder/'completed.json').relative_to(root));done=json.loads(done_path.read_text())
        status_path=regular_task_file(root,'logs/job-'+c['job_id']+'-status.json');status=json.loads(status_path.read_text())
        if (status['exit_code']!=0 or status['source_commit']!=c['commit'] or done['commit']!=c['commit']
                or done['job_id']!=c['job_id'] or not done.get('folds')
                or not all(r.get('checkpoint_replay_verified') for r in done['folds'])):
            raise ValueError('Completed replay-verified smoke provenance required')
        expected={str(r['drug'])+'_'+format(r['dose_encoded'],'g') for r in done['folds']}
        present={p.parent.name for p in folder.glob('*/task_state.pt')}
        if not present:continue
        if present!=expected:raise ValueError('Exact completed smoke checkpoint set required')
        for fold in sorted(expected):
            relative='runs/state-dose/'+name+'/'+fold+'/task_state.pt';path=regular_task_file(root,relative)
            items.append({'path':relative,'size':path.stat().st_size,'sha256':sha256_file(path),
                'kind':'obsolete-integration-smoke-checkpoint','run_config_sha256':sha256_file(config_path),
                'run_completed_sha256':sha256_file(done_path),'status_sha256':sha256_file(status_path)})
    runtime=root/'logs/gf-runtime-3025.json'
    if runtime.exists():
        r=json.loads(runtime.read_text());s=json.loads((root/'logs/job-3025-status.json').read_text())
        if not (r.get('base_fingerprint_verified_unchanged') and s['exit_code']==0 and r['commit']==s['source_commit']):
            raise ValueError('Completed isolated runtime required before retiring installation wheel')
        spec=json.loads((root/'configs/torch-cu128-wheel.json').read_text())
        if Path(spec['filename']).name!=spec['filename'] or not spec['filename'].startswith('torch-2.7.1+cu128-'):
            raise ValueError('Only the pinned completed Torch installation cache is eligible')
        relative='cache/fm-wheels/'+spec['filename']
        if (root/relative).exists():
            path=regular_task_file(root,relative)
            if path.stat().st_size!=spec['size'] or sha256_file(path)!=spec['sha256']:
                raise ValueError('Publisher-verified installation wheel required')
            items.append({'path':relative,'size':spec['size'],'sha256':spec['sha256'],
                'kind':'redundant-completed-installation-wheel','runtime_record_sha256':sha256_file(runtime)})
    return sorted(items,key=lambda r:r['path'])


def make_plan(root):
    root=Path(root).resolve();items=candidates(root)
    return {'schema_version':1,'task_root':str(root),'candidates':items,
        'reclaimable_bytes':sum(r['size'] for r in items),
        'scope':'Retire only obsolete 1-2-step integration checkpoint binaries and a completed installation cache; preserve all scientific checkpoints, predictions, configs, logs and source'}


def apply_plan(root, plan):
    root=Path(root).resolve()
    if plan.get('schema_version')!=1 or plan.get('task_root')!=str(root):
        raise ValueError('Exact task retirement plan required')
    current=make_plan(root)
    if current['candidates']!=plan['candidates']:
        raise ValueError('Retirement candidates or source/checkpoint checksums changed')
    # Validate the entire set again before unlinking any named regular file.
    paths=[regular_task_file(root,r['path']) for r in plan['candidates']]
    for path in paths:path.unlink()
    return plan['candidates']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True)
    parser.add_argument('--apply-plan',type=Path);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real artifact hashing/retirement requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    from install_geneformer_runtime import base_fingerprint
    root=Path.cwd().resolve();started=time.perf_counter();before=base_fingerprint(root)
    gf_python=root/'.venv-gf/bin/python'
    gf_before=subprocess.check_output([str(gf_python),'-m','pip','freeze'],text=True)
    output=root/'runs/storage-audit'/args.run_id;output.mkdir(parents=True,exist_ok=False)
    if args.apply_plan:
        source=args.apply_plan.resolve()
        if not source.is_relative_to(root/'runs/storage-audit'):
            raise ValueError('An audited task-local plan is required')
        plan=json.loads(source.read_text());retired=apply_plan(root,plan)
    else:
        plan=make_plan(root);retired=[]
    (output/'plan.json').write_text(json.dumps(plan,indent=2))
    after=base_fingerprint(root);gf_after=subprocess.check_output([str(gf_python),'-m','pip','freeze'],text=True)
    if before!=after or gf_before!=gf_after:raise RuntimeError('Installed State or GF environment fingerprint changed')
    record={'schema_version':1,'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'dry_run':args.apply_plan is None,'plan_sha256':sha256_file(output/'plan.json'),
        'retired':retired,'reclaimable_bytes':plan['reclaimable_bytes'],'environments_unchanged':True,
        'seconds':time.perf_counter()-started,'scope':plan['scope']}
    (output/'completed.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
