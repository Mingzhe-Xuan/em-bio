"""Pair DSSC with unchanged original predictions and replay saved metrics."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','layout','prepared','aggregate','fit-root','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--layout-sha256',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual original paired statistics require immutable Slurm execution')
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.paired_analysis.io import canonical_folds,original_main
    from emfm.evaluation.paired_analysis.stats import sample_errors,pair_summary
    from emfm.models.deconvolution_baselines import fraction_mse
    from run import digest,write,seal,validate
    code=Path(__file__).resolve().parents[2]
    plan=json.loads((code/'configs/dssc-major-v1.json').read_text())
    original=json.loads((code/'configs/deconvolution-paired-strong-neighbors-v1.json').read_text())
    if digest(a.layout)!=a.layout_sha256:raise ValueError('Exact original producer layout required')
    layout=json.loads(a.layout.read_text());parents={}
    for name in ['main-biology','main-cellbench','main-gse220605']:
        spec=original['parents'][name];folder=Path(layout[name]['directory'])
        status=Path('logs/job-'+spec['job_id']+'-status.json')
        if digest(status)!=spec['status_sha256']:raise ValueError('Exact original status required')
        validated_method_run(folder,status,spec['source'],spec['manifest_sha256']);parents[name]=folder
    spec=original['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    canonical=canonical_folds(a.input,index,original['expected_folds']);main=original_main(parents,canonical)
    aggregate=validate(a.aggregate);validate(a.prepared)
    if aggregate['prepared_manifest_sha256']!=digest(a.prepared/'completed.json'):raise ValueError('Exact prepared input required')
    a.output.mkdir(parents=True,exist_ok=False)
    results=[];replays=[];per_type=[]
    cases={}
    for item in index:
        folder=a.fit_root/item['directory'];validate(folder)
        case=json.loads((folder/'results.json').read_text());cases[item['dataset'],item['fold']]=(folder,case)
    for selector in plan['selectors']:
        for dataset,nfolds in plan['datasets'].items():
            ea=[];eb=[];weights=[];clusters=[];type_errors_a=[];type_errors_b=[];stationary=0;failed=[]
            for key,f in canonical.items():
                if key[0]!=dataset:continue
                folder,case=cases[key];s=next(r for r in case['selectors'] if r['selector']==selector)
                r=next((r for r in s['runs'] if r['initialization']==0),None)
                if r is None or not main[key]['qualified'] or main[key]['prediction'] is None:
                    failed.append(key[1]);continue
                stationary+=int(r['qualified'])
                with np.load(folder/(selector+'-init0-predictions.npz'),allow_pickle=False) as z:
                    if not np.array_equal(z['truth'],f['truth']) or not np.array_equal(z['groups'].astype(str),f['groups']):
                        raise ValueError('Exact original truth/group axes required')
                    prediction=z['calibrated_full-rna'].copy()
                mse=fraction_mse(prediction,f['truth'],f['groups'])
                if abs(mse-r['fixed_budget_MSE'])>1e-12:raise ValueError('Saved DSSC macro MSE replay failed')
                replays.append({'dataset':dataset,'fold':key[1],'selector':selector,'MSE':mse})
                ea.extend(sample_errors(main[key]['prediction'],f['truth']));eb.extend(sample_errors(prediction,f['truth']))
                weights.extend(f['weights']);clusters.extend(f['clusters'])
                type_errors_a.extend((main[key]['prediction']-f['truth'])**2)
                type_errors_b.extend((prediction-f['truth'])**2)
            header={'dataset':dataset,'selector':selector,'initialization':0,'stationary_folds':stationary,
                'expected_folds':nfolds,'primary':selector==plan['primary_selector'],
                'DSSC_scope':'Complete finite native budget outputs; stationarity is reported separately',
                'GPGA_scope':'Original qualified frozen outputs','complete':not failed,'failed_folds':failed}
            if failed:results.append(header);continue
            seed=int.from_bytes(hashlib.sha256((str(original['seed'])+'|'+dataset).encode()).digest()[:4],'big')
            stats=pair_summary(ea,eb,weights,clusters,repeats=original['sensitivity_repeats'],seed=seed)
            if abs(stats['RMSE_a']-original['replay_RMSE']['shared_count4'][dataset])>original['replay_tolerance']:
                raise ValueError('Frozen GPGA RMSE replay failed')
            results.append({**header,**stats})
            w=np.asarray(weights)
            names=next(f['item']['components'] for key,f in canonical.items() if key[0]==dataset)
            for kind,name in enumerate(names):
                per_type.append({'dataset':dataset,'selector':selector,'type':name,
                    'GPGA_RMSE':float(np.sqrt(w@np.asarray(type_errors_a)[:,kind])),
                    'DSSC_RMSE':float(np.sqrt(w@np.asarray(type_errors_b)[:,kind]))})
    write(a.output/'paired-effects.json',results);write(a.output/'metric-replay.json',replays)
    write(a.output/'per-type-errors.json',per_type)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'aggregate_manifest_sha256':digest(a.aggregate/'completed.json'),'layout_sha256':a.layout_sha256,
        'fixed_prediction_analysis_only':True,'population_CI':False,'paper_updated':False})


if __name__=='__main__':main()
