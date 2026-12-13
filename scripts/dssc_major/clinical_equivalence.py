"""Verify certified clinical outputs against completed panels of full searches."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original-root','certified-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Clinical prediction equivalence checks require immutable Slurm execution')
    import numpy as np
    from run import digest,write,seal,validate
    rows=[];parents=[]
    for case in ['blood-full','pancreas-core','pancreas-full']:
        old=a.original_root/case;new=a.certified_root/case;m=validate(new)
        original=json.loads((old/'config.json').read_text())
        if (m['search_mode']!='certified-pcc' or m['parent_manifest_sha256']!=original['parent_manifest_sha256']
                or m['plan_sha256']!=original['plan_sha256']):
            raise ValueError('Identical original inputs, model plan and explicit exact search required')
        previous=json.loads((old/'fit-summary.json').read_text())
        current=json.loads((new/'fit-summary.json').read_text())
        if [r['panel'] for r in current]!=[500,1000,2000]:raise ValueError('All original panels required')
        if not previous:raise ValueError('At least one completed original panel per clinical scope required')
        for row in current:
            proof=row['search']
            if proof['certified']:
                if set(proof['certificates'])!={'paper-pcc','code-pcc'} or any(r['score']!=1. for r in proof['certificates'].values()):
                    raise ValueError('Both exact rounded source-score ceiling certificates required')
            elif not proof['fallback_full_grid']:raise ValueError('Uncertified search must exhaust the original grid')
        for prior in previous:
            panel=prior['panel'];stem='panel-'+str(panel);nextrow=next(r for r in current if r['panel']==panel)
            for filename in ['bulk.tsv','reference.tsv']:
                if digest(old/stem/'prepared'/filename)!=digest(new/stem/'prepared'/filename):
                    raise ValueError('Original preprocessed expression matrices must be byte-identical')
            with np.load(old/(stem+'-predictions.npz'),allow_pickle=False) as z:before={k:z[k] for k in z.files}
            with np.load(new/(stem+'-predictions.npz'),allow_pickle=False) as z:after={k:z[k] for k in z.files}
            for selector in ['paper-pcc','code-pcc']:
                if prior['settings'][selector]['parameters']!=nextrow['settings'][selector]['parameters']:
                    raise ValueError('Exact full-grid/certified hyperparameter equality required')
                method='DSSC-'+selector
                np.testing.assert_array_equal(before[method+'__qualified'],after[method+'__qualified'])
                delta=float(np.max(np.abs(before[method]-after[method])))
                if delta>1e-10:raise ValueError('Original and certified clinical predictions differ')
                rows.append({'case':case,'panel':panel,'selector':selector,'prediction_max_absolute_difference':delta,
                    'exact_hyperparameters':True,'byte_identical_preprocessed_matrices':True,
                    'old_full_case_complete':(old/'completed.json').exists()})
        parents.append({'case':case,'certified_job':m['job_id'],'certified_manifest_sha256':digest(new/'completed.json'),
                        'old_completed_panels':[r['panel'] for r in previous]})
    a.output.mkdir(parents=True,exist_ok=False);write(a.output/'equivalence.json',rows)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'parents':parents,'all_three_clinical_scopes_validated':True,
        'partial_old_panels_used_only_for_equivalence':True,'primary_algorithm_or_parameters_changed':False,
        'tolerance':1e-10,'paper_updated':False})


if __name__=='__main__':main()
