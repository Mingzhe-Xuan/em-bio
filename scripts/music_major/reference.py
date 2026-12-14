"""Finite whole-donor reference deletions on unchanged biological queries."""
import argparse,json,os,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','author','rscript','r-library','output','anchor']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--anchor-sha256',required=True)
    p.add_argument('--method',choices=['music','music2-t'],required=True)
    p.add_argument('--dataset',choices=['kang','baron'],required=True)
    p.add_argument('--seed',type=int,default=20261214);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Immutable Slurm required')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.music_major.native import infer
    from emfm.evaluation.music2_baseline.study import validate_parent,seal,write
    from emfm.evaluation.external_baselines.io import validated_bundle
    plan=json.loads(Path('configs/deconvolution-state-mixture-v1.json').read_text())['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+plan['job_id']+'-status.json'),plan['source'],plan['manifest_sha256'])
    parent=validate_parent(a.anchor,a.anchor_sha256)
    if parent['method']!=a.method or parent['dataset']!=a.dataset or parent['seed']!=a.seed:raise ValueError('Exact baseline seed/dataset anchor required')
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for item in [r for r in index if r['dataset']==a.dataset]:
        folder=a.input/item['directory']
        with np.load(folder/'input.npz',allow_pickle=False) as z:y=z['queries'];t=z['source_types'];groups=z['source_groups'].astype(str)
        source=sparse.load_npz(folder/'source-counts.npz')
        with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth=z['truth']
        anchor_file=a.anchor/(item['directory']+'-predictions.npz')
        anchor=np.load(anchor_file,allow_pickle=False)['prediction'] if anchor_file.exists() else None
        for omitted in [None,*sorted(set(groups))]:
            entry={'dataset':a.dataset,'fold':item['fold'],'omitted':omitted,'method':a.method,'seed':a.seed,
                'budget_valid':False,'author_stopped':False,'MSE':None,'prediction':None,'anchor_replay_max_absolute_error':None}
            try:
                keep=np.ones(len(t),bool) if omitted is None else groups!=omitted
                q,valid,stop,detail=infer(source[keep],t[keep],groups[keep],y,item['query_ids'],len(item['components']),
                    author=a.author,rscript=a.rscript,r_library=a.r_library,output=a.output/item['directory']/('anchor' if omitted is None else 'drop-'+omitted),
                    mode=a.method,unit='single-cell',seed=a.seed,excluded=item['original_case_audit']['donor'])
                entry.update(budget_valid=bool(valid.all()),author_stopped=bool(stop.all() and valid.all()),
                    prediction=q.tolist() if valid.all() else None,MSE=float(np.mean((q-truth)**2)) if valid.all() else None)
                if omitted is None:
                    if anchor is None or not valid.all():raise ValueError('Complete original anchor required before omissions')
                    error=float(np.max(np.abs(q-anchor)));entry['anchor_replay_max_absolute_error']=error
                    if error>1e-12:raise ValueError('Original anchor must replay at1e-12')
                elif anchor is not None and valid.all():entry['L1_prediction_drift']=float(np.mean(np.abs(q-anchor).sum(1)))
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:entry['error']=type(exc).__name__+': '+str(exc)
            rows.append(entry);write(a.output/'reference-results.json',rows)
            print('MUSIC_REFERENCE',a.dataset,item['fold'],omitted,entry['budget_valid'],flush=True)
            if omitted is None and (entry.get('error') or not entry['budget_valid']):
                for missing in sorted(set(groups)):
                    rows.append({**entry,'omitted':missing,'budget_valid':False,'author_stopped':False,'MSE':None,'prediction':None,
                        'error':'Deletion blocked by unreplayed original anchor'})
                break
    expected={'kang':128,'baron':16}[a.dataset]
    if len(rows)!=expected:raise ValueError('Every original anchor/reference omission required')
    write(a.output/'reference-results.json',rows)
    write(a.output/'summary.json',{'planned_contexts':expected,'finite_contexts':sum(r['budget_valid'] for r in rows),
        'native_stopped_contexts':sum(r['author_stopped'] for r in rows),'population_CI':False,'overlapping_deletions_independent':False})
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'kind':'reference','method':a.method,'dataset':a.dataset,'seed':a.seed,'anchor_sha256':a.anchor_sha256})


if __name__=='__main__':main()
