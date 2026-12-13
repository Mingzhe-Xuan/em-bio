"""Render revised displays using an immutable, already scored data package."""
import argparse
import os
from pathlib import Path
import shutil
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--parent-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Saved-data rendering requires immutable Slurm execution')
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'scripts/dssc_major'))
    from run import digest,validate,seal
    if digest(a.parent/'completed.json')!=a.parent_sha256:
        raise ValueError('Exact adopted display parent required')
    parent=validate(a.parent)
    a.output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(a.parent/'data',a.output/'data')
    from figures import render
    render(a.output)
    for extension in ['pdf','svg']:
        shutil.copyfile(a.parent/'figures'/('applications-existing.'+extension),
                        a.output/'figures'/('applications-existing.'+extension))
    data_names={name for name in parent['artifacts'] if name.startswith('data/')}
    if {p.relative_to(a.output).as_posix() for p in (a.output/'data').rglob('*') if p.is_file()}!=data_names:
        raise ValueError('Same complete plotting-data file set required')
    for name in data_names:
        if digest(a.output/name)!=parent['artifacts'][name]['sha256']:
            raise ValueError('Original plotting data changed: '+name)
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'parent_manifest_sha256':a.parent_sha256,'parent_source_commit':parent['source_commit'],
        'parent_job_id':parent['job_id'],'models_refitted':False,'scores_recomputed':False,
        'plotting_data_byte_identical':True,'categorical_summaries':'bar plots; random median with all five seeds and min-max',
        'heldout_source_NLL_displayed':False,
        **{name:parent[name] for name in ['method_datasets_replayed','per_type_rows','scatter_rows']}})
    print('BAR_DISPLAYS_COMPLETE',len(data_names),'unchanged data files')


if __name__=='__main__':main()
