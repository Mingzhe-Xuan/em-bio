"""Audit the exact score-bound argmax against every completed original fold."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared','fit-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Complete real-fold selection audit requires immutable Slurm execution')
    from emfm.evaluation.dssc_major.certified import pcc_bound_selection
    from emfm.evaluation.dssc_major.core import select_parameters
    from run import validate,digest,write,seal
    code=Path(__file__).resolve().parents[2];plan=json.loads((code/'configs/dssc-major-v1.json').read_text())
    validate(a.prepared);index=json.loads((a.prepared/'index.json').read_text());results=[]
    for item in index:
        folder=a.fit_root/item['directory'];m=validate(folder)
        full=[r for r in json.loads((folder/'all-cv-candidates.json').read_text()) if r['folds']==5]
        lookup={(r['lambda1'],r['lambda2'],r['lambdaC']):r for r in full}
        rows,proof=pcc_bound_selection(lambda c:lookup[0,0,c],lambda:full,plan)
        fitted=json.loads((folder/'results.json').read_text())
        for selector in ['paper-pcc','code-pcc']:
            selection=next(r for r in fitted['selectors'] if r['selector']==selector)
            parameters,score=select_parameters(rows,selector,plan)
            if parameters!=selection['parameters'] or score!=selection['cv_score']:
                raise ValueError('Certified selection differs from original complete grid')
        results.append({'directory':item['directory'],'dataset':item['dataset'],'proof':proof,
                        'fitted_parent_sha256':digest(folder/'completed.json')})
    if len(results)!=sum(plan['datasets'].values()):raise ValueError('Every original fold required')
    a.output.mkdir(parents=True,exist_ok=False);write(a.output/'selection-audit.json',results)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'complete_original_folds':len(results),'all_parameter_and_source_score_selections_replayed':True,
        'query_truth_used':False,'paper_updated':False})


if __name__=='__main__':main()
