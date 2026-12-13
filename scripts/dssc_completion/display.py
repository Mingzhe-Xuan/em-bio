"""Export and plot absolute manuscript results from sealed saved predictions."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Saved-data processing and scientific rendering require immutable Slurm execution')
    code=Path(__file__).resolve().parents[2];sys.path.insert(0,str(code/'scripts/dssc_major'))
    from run import validate,digest,write,seal
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.paired_analysis.io import canonical_folds,original_main,external_predictions,aligned_prediction
    from emfm.evaluation.dssc_completion.display import absolute_errors,canonical_sample_ids
    from emfm.evaluation.paired_analysis.study import write_rows
    if digest(a.plan)!=a.plan_sha256:raise ValueError('Exact display source plan required')
    plan=json.loads(a.plan.read_text());root=Path(plan['root'])
    a.output.mkdir(parents=True,exist_ok=False)
    data=a.output/'data';data.mkdir()
    def table(name,rows):
        keys=list(dict.fromkeys(k for r in rows for k in r))
        write_rows(data/(name+'.tsv'),[{k:r.get(k) for k in keys} for r in rows])
    for name,spec in plan['copies'].items():
        src=Path(spec['source'])
        if src.stat().st_size!=spec['size'] or digest(src)!=spec['sha256']:raise ValueError('Copied input SHA: '+name)
        dest=data/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    evidence=json.loads((code/'docs/paper/english/evidence.json').read_text())
    original=json.loads((code/'configs/deconvolution-paired-strong-neighbors-v1.json').read_text())
    spec=original['parents']['input-bundle'];bundle=root/'runs/external-baseline-inputs/original-four-benchmarks-v1'
    index,_=validated_bundle(bundle,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    canonical=canonical_folds(bundle,index,original['expected_folds'])
    parents={}
    for name,spec in plan['main_parents'].items():
        folder=Path(spec['directory'])
        validated_method_run(folder,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
        parents[name]=folder
    predictions={'shared_count4':original_main(parents,canonical)}
    for method,spec in plan['statistical'].items():
        folder=Path(spec['directory'])
        validated_method_run(folder,Path(spec['status']),spec['source'],spec['manifest_sha256'])
        predictions[method]=external_predictions(folder,canonical,method)
    primary=json.loads((data/'DSSC-main-summary.json').read_text())
    dssc_expected={}
    for row in primary['metrics']:
        if row['selector']=='paper-pcc':
            dssc_expected[row['dataset']]=next(v['fixed_budget_RMSE'] for v in row['initializations'] if v['initialization']==0)
    predictions['DSSC-paper-pcc']={}
    fit_root=root/'runs/dssc-major-v1/main/fits'
    for key,f in canonical.items():
        folder=fit_root/f['item']['directory'];validate(folder)
        with np.load(folder/'paper-pcc-init0-predictions.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['truth'],f['truth'])
            predictions['DSSC-paper-pcc'][key]={'qualified':True,'prediction':z['calibrated_full-rna'].copy()}
    for method,spec in plan['native'].items():
        predictions[method]={}
        folder=Path(spec['biological']['directory'])
        validated_method_run(folder,Path(spec['biological']['status']),spec['biological']['source'],spec['biological']['manifest_sha256'])
        for key,f in canonical.items():
            if key[0] in ['kang','baron']:
                path=folder/f['item']['directory']/'predictions.npz';field='native-inner-selected';idkey='sample_ids'
            else:
                record=next(r for r in spec['technical'] if r['dataset']==key[0] and r['fold']==key[1])
                path=Path(record['source']);field=record['field'];idkey='cell_ids'
                if path.stat().st_size!=record['size'] or digest(path)!=record['sha256']:raise ValueError('Frozen technical prediction changed')
            with np.load(path,allow_pickle=False) as z:
                ids=canonical_sample_ids(z[idkey],f['ids'],key[0],key[1])
                r={'sample_ids':ids,'truth':f['truth'] if idkey=='sample_ids' else z['nominal_fractions'], 'prediction':z[field]}
                q=aligned_prediction(r,f)
            predictions[method][key]={'qualified':True,'prediction':q}
    expected={r[1]:dict(zip([d.lower() for d in evidence['datasets']],r[2])) for r in evidence['main']}
    expected['blend-default-full-rna']=expected.pop('blend-author-default-full-rna')
    expected['blend-emmap-full-rna']=expected.pop('blend-author-emmap-full-rna')
    expected['DSSC-paper-pcc']=dssc_expected
    metrics,types,points=[],[],[]
    for method,values in predictions.items():
        m,t,s=absolute_errors(canonical,values,expected[method])
        metrics.extend({'method':method,**r} for r in m)
        types.extend({'method':method,**r,'RMSE_x100':100*r['RMSE']} for r in t)
        points.extend({'method':method,**r} for r in s)
    table('main-metric-replay',metrics);table('per-type-errors',types);table('prediction-scatter',points)
    main=[]
    for label,method,values in evidence['main']:
        for dataset,value in zip(evidence['datasets'],values):
            main.append({'dataset':dataset.lower(),'method':'GPGA' if method=='shared_count4' else label,
                         'RMSE':value,'RMSE_x100':100*value,'initialization_SD':None,'scope':'original adopted estimate'})
    for row in primary['metrics']:
        if row['selector']=='paper-pcc':main.append({'dataset':row['dataset'],'method':'DSSC','RMSE':row['initialization_mean_RMSE'],
            'RMSE_x100':100*row['initialization_mean_RMSE'],'initialization_SD':row['initialization_sd_RMSE'],'scope':'mean of three final initializations'})
    table('main-results',main)
    table('source-NLL',[{'dataset':d,'grouping':label,'NLL_per_RNA':v} for d in ['kang','baron']
          for label,v in zip(evidence['source_prediction']['labels'],evidence['source_prediction'][d])])
    table('capacity',[{'dataset':d.lower(),'M':m,'RMSE':v,'RMSE_x100':None if v is None else v*100}
          for m,vs in evidence['capacity'] for d,v in zip(evidence['datasets'],vs)])
    group_values={'common-log':[.03713307,.02497191,.07756258,.01776429],
                  'type-log':[.03531732,.02898032,.07721786,.01772402]}
    table('grouping-controls',[{'dataset':d.lower(),'grouping':g,'RMSE':v,'RMSE_x100':v*100}
          for g,vs in group_values.items() for d,v in zip(evidence['datasets'],vs)])
    state=json.loads((data/'state-curves.json').read_text())
    table('state-absolute-curves',[{'method':r['method'],'strength':r['strength'],'RMSE_x100':100*np.sqrt(r['MSE']),
        'MSE':r['MSE'],'L1_drift':r['L1_drift'],'donors':r['donors'],'queries':r['queries']} for r in state])
    table('efficiency-original-ledger',evidence['efficiency'])
    table('efficiency-matched-DSSC',json.loads((data/'efficiency-matched.json').read_text()))
    biological=root/'runs/deconvolution-program-evidence/appendix-original-program-evidence-go-reactome-kegg-v1'
    done=validate(biological)
    if digest(biological/'completed.json')!=plan['GO_parent_sha256']:raise ValueError('Current three-database family required')
    for name in ['enrichment_all.tsv','source_response.tsv']:
        shutil.copyfile(biological/name,data/name)
    reference=[]
    old=json.loads((data/'BLEND-reference.json').read_text())
    for dataset,block in old['datasets'].items():
        for method,scopes in block['effects'].items():
            for scope,rows in scopes.items():
                if scope not in ['fixed_original_queries','whole_cohort_deletion']:continue
                for row in rows:
                    for name,mse in row['method_MSE'].items():
                        r={'dataset':dataset,'method':name,'scope':scope,'omitted':row['omitted_reference_donor'],'RMSE':None if mse is None else np.sqrt(mse)}
                        if r not in reference:reference.append(r)
    with (data/'EMixed-reference.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            for method,mse in ast.literal_eval(row['method_MSE']).items():
                r={'dataset':row['dataset'],'method':method,'scope':'fixed_original_queries','omitted':row['omitted_reference_donor'],'RMSE':None if mse is None else np.sqrt(mse)}
                if r not in reference:reference.append(r)
    with (data/'EMixed-cohort-reference.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            for method,rmse in ast.literal_eval(row['RMSE']).items():
                reference.append({'dataset':row['dataset'],'method':method,'scope':'whole_cohort_deletion',
                                  'omitted':row['omitted'],'RMSE':rmse})
    deletion=json.loads((data/'DSSC-reference-summary.json').read_text())
    for dataset,block in deletion.items():
        for r in block['absolute_errors']:
            reference.append({'dataset':dataset,'method':'DSSC-paper-pcc','scope':{'fixed-query':'fixed_original_queries','changing-cohort':'whole_cohort_deletion'}[r['scope']],'omitted':r['omitted'],'RMSE':r['mean_RMSE']})
    unique={}
    for row in reference:
        key=tuple(row[k] for k in ['dataset','method','scope','omitted'])
        if key in unique:
            if abs(unique[key]['RMSE']-row['RMSE'])>1e-12:raise ValueError('Shared original deletion anchors disagree')
        else:unique[key]=row
    table('reference-absolute-errors',list(unique.values()))
    table('dataset-protocol',[{'dataset':d,'placement':'appendix' if d=='cellbench' else 'main',
        'folds':n,'evaluation_rows':sum(len(f['ids']) for k,f in canonical.items() if k[0]==d),
        'independent_donors':{'kang':8,'baron':4}.get(d),'target':next(f['item']['target'] for k,f in canonical.items() if k[0]==d),
        'evaluation_rule':'original composition-equal then fold-equal MSE; square root after aggregation'} for d,n in original['expected_folds'].items()])
    table('baseline-budgets',plan['baseline_budgets'])
    write(data/'display-contract.json',{'main_datasets':['gse220605','baron','kang'],'appendix_datasets':['cellbench'],
        'error_scale':'absolute RMSE x100; raw NLL per RNA, MSE area and L1 drift',
        'per_type_and_scatter_DSSC_initialization':0,'main_DSSC_estimate':'three-initialization mean and SD',
        'native_CV':'unlabeled query expression and source-derived anchors, reference-recovery scoring; no query proportion labels',
        'GO_family':'each case all programs x GO BP/Reactome/KEGG terms; ORA and expression/detection-matched BH separately',
        'models_refitted':False,'population_CI_claimed':False})
    from figures import render
    render(a.output)
    for extension in ['pdf','svg']:
        shutil.copyfile(data/('applications-existing.'+extension),a.output/'figures'/('applications-existing.'+extension))
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'plan_sha256':a.plan_sha256,'models_refitted':False,'method_datasets_replayed':len(metrics),
        'per_type_rows':len(types),'scatter_rows':len(points),'GO_parent_sha256':digest(biological/'completed.json')})
    print('ABSOLUTE_DISPLAY_PACKAGE_COMPLETE',len(metrics),len(types),len(points))


if __name__=='__main__':main()
