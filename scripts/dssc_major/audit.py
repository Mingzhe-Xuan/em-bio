"""Independent all-readout, all-initialization replay of immutable DSSC results."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','prepared','aggregate','fit-root','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--traces',action='store_true')
    p.add_argument('--source-cache',type=Path);p.add_argument('--rscript',type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual complete result audit requires immutable Slurm execution')
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.dssc_major.analysis import initialization_summary
    from emfm.models.deconvolution_baselines import fraction_mse
    from run import digest,write,seal,validate
    code=Path(__file__).resolve().parents[2];pp=code/'configs/dssc-major-v1.json'
    plan=json.loads(pp.read_text());base=json.loads((code/plan['base_protocol']).read_text());spec=base['input']
    if a.traces:
        from emfm.evaluation.dssc_baseline.adapter import verified_author
        from emfm.evaluation.dssc_major.core import rscript_call,csv_rows
        author=verified_author(a.source_cache,json.loads((code/base['author_manifest']).read_text()))
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    original=validate(a.aggregate);validate(a.prepared)
    if original['plan_sha256']!=digest(pp) or original['prepared_manifest_sha256']!=digest(a.prepared/'completed.json'):
        raise ValueError('Exact immutable full-search plan and panel required')
    a.output.mkdir(parents=True,exist_ok=False);cases=[];replays=[]
    for item in index:
        folder=a.fit_root/item['directory'];m=validate(folder)
        if m['plan_sha256']!=digest(pp) or m['prepared_manifest_sha256']!=original['prepared_manifest_sha256']:
            raise ValueError('Exact common prepared inputs and source search plan required')
        case=json.loads((folder/'results.json').read_text());cases.append(case)
        with np.load(a.input/item['directory']/'evaluation.npz',allow_pickle=False) as z:truth,groups=z['truth'],z['groups']
        for selected in case['selectors']:
            for run in selected['runs']:
                saved=folder/(selected['selector']+'-init'+str(run['initialization'])+'-predictions.npz')
                with np.load(saved,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['truth'],truth);np.testing.assert_array_equal(z['groups'],groups)
                    errors={name:fraction_mse(z['calibrated_'+name],truth,groups) for name in run['readout_MSE']}
                for name,value in errors.items():
                    if abs(value-run['readout_MSE'][name])>1e-12:raise ValueError('Saved full readout MSE mismatch')
                if abs(errors['full-rna']-run['fixed_budget_MSE'])>1e-12:raise ValueError('Saved fixed-budget MSE mismatch')
                replays.append({'directory':item['directory'],'selector':selected['selector'],
                                'initialization':run['initialization'],'readout_MSE':errors})
    metrics=[];support=[];frequencies=[]
    for dataset,n in plan['datasets'].items():
        own=[r for r in cases if r['info']['dataset']==dataset]
        if len(own)!=n:raise ValueError('Every original case, including failures, required')
        support.append({'dataset':dataset,'folds':n,'retained_genes':[r['info'].get('preprocessing',{}).get('retained_genes') for r in own]})
        for selector in plan['selectors']:
            selected=[next(r for r in c['selectors'] if r['selector']==selector) for c in own]
            metrics.append({'dataset':dataset,'selector':selector,**initialization_summary([r['runs'] for r in selected],plan['final_initializations'],n)})
            counts=Counter(tuple(r['parameters'][key] for key in ['lambda1','lambda2','lambdaC']) for r in selected if 'parameters' in r)
            frequencies.append({'dataset':dataset,'selector':selector,'parameters':[
                {'lambda1':key[0],'lambda2':key[1],'lambdaC':key[2],'folds':value} for key,value in sorted(counts.items())],
                'failed_selectors':sum('parameters' not in r for r in selected)})
    write(a.output/'metrics.json',metrics);write(a.output/'all-readout-replay.json',replays)
    write(a.output/'gene-support.json',support);write(a.output/'parameter-frequencies.json',frequencies)
    if a.traces:
        traces=[]
        for dataset in plan['datasets']:
            case=next(r for r in cases if r['info']['dataset']==dataset);info=case['info']
            for selector in ['paper-pcc','paper-positive']:
                selected=next(r for r in case['selectors'] if r['selector']==selector)
                if 'parameters' not in selected:
                    traces.append({'directory':info['directory'],'selector':selector,'error':selected.get('error')});continue
                parameters=selected['parameters'];out=a.output/'traces'/info['directory']/selector
                rscript_call('trace',author,out,info['seed'],[(a.prepared/info['directory']).resolve(),
                    plan['final_max_iter'],plan['final_tolerance'],parameters['lambda1'],parameters['lambda2'],
                    parameters['lambdaC'],'100,300,1000,3000,10000'],a.rscript)
                traces.append({'directory':info['directory'],'selector':selector,'parameters':parameters,
                    'checkpoints':csv_rows(out/'fit.csv'),'extended_budget_is_diagnostic_only':True})
        write(a.output/'native-objective-traces.json',traces)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'aggregate_manifest_sha256':digest(a.aggregate/'completed.json'),'plan_sha256':digest(pp),
        'all_stored_readouts_replayed':True,'replayed_final_fits':len(replays),'paper_updated':False,
        'strict_means_native_relative_iterate_change_not_KKT_certificate':True})


if __name__=='__main__':main()
