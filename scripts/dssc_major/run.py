"""Immutable Slurm stages for a complete DSSC major-comparator search."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)), encoding='utf-8')


def seal(out, record):
    write(out/'completed.json', {**record, 'complete': True, 'artifacts': {
        p.relative_to(out).as_posix():{'size':p.stat().st_size,'sha256':digest(p)}
        for p in out.rglob('*') if p.is_file() and p.name!='completed.json'}})


def validate(folder, prefix=None):
    folder=Path(folder);m=json.loads((folder/'completed.json').read_text())
    if not m['complete']:raise ValueError('Complete immutable parent required')
    status=json.loads(Path('logs/job-'+m['job_id']+'-status.json').read_text())
    if status['exit_code']!=0 or status['source_commit']!=m['source_commit']:raise ValueError('Exact successful parent receipt required')
    for name,a in m['artifacts'].items():
        if prefix and not name.startswith(prefix+'/') and name not in ['config.json','index.json']:continue
        p=folder/name
        if not p.resolve().is_relative_to(folder.resolve()) or p.is_symlink() or p.stat().st_size!=a['size'] or digest(p)!=a['sha256']:
            raise ValueError('Parent artifact changed: '+name)
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','search','finish','collect'],required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/dssc-major-v1.json'))
    p.add_argument('--output',type=Path,required=True)
    for name in ['input','input-status','prepared','search-root','fit-root','source-cache','rscript']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--case');p.add_argument('--chunk',choices=['full','quick'],default='full');p.add_argument('--lambdaC',type=float)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real preparation, search, fitting and evaluation require immutable Slurm execution')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.dssc_major.core import prepare_arrays,rscript_call,csv_rows,select_parameters,fit_prepared,validate_candidates
    from emfm.evaluation.dssc_baseline.adapter import verified_author
    from emfm.evaluation.dssc_baseline.anchors import inference_batch
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.study import calibrated_prediction
    from emfm.models.deconvolution_baselines import fraction_mse

    code=Path(__file__).resolve().parents[2]
    plan_path=args.plan if args.plan.is_absolute() else code/args.plan
    plan=json.loads(plan_path.read_text());base=json.loads((code/plan['base_protocol']).read_text())
    source_manifest=json.loads((code/base['author_manifest']).read_text())
    author=verified_author(args.source_cache,source_manifest) if args.stage!='collect' else None
    args.output.mkdir(parents=True,exist_ok=False)
    record={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'plan_sha256':digest(plan_path),'base_protocol_sha256':digest(code/plan['base_protocol']),
            'stage':args.stage,'case':args.case,'author_revision':base['author_revision'],'paper_updated':False}
    write(args.output/'config.json',record)
    if args.stage=='prepare':
        spec=base['input']
        if digest(args.input_status)!=spec['status_sha256']:raise ValueError('Exact original input receipt required')
        index,parent=validated_bundle(args.input,args.input_status,spec['source'],spec['manifest_sha256'])
        result=[]
        for item in index:
            folder=args.input/item['directory'];out=args.output/item['directory']
            info={**item,'ready':False}
            try:
                with np.load(folder/'input.npz',allow_pickle=False) as z:
                    x,types,groups,labels=z['queries'],z['source_types'],z['source_groups'],z['calibration_labels']
                source=sparse.load_npz(folder/'source-counts.npz');k=len(item['components'])
                seed=int.from_bytes(hashlib.sha256((str(base['seed'])+'|'+item['dataset']+'|'+item['fold']).encode()).digest()[:4],'big')
                batch,adaptation=inference_batch(item['dataset'],x,source,types,groups,k,seed,base,item.get('original_case_audit'))
                detail=prepare_arrays(batch,source,types,k,base['preprocessing'],author,out,seed,args.rscript)
                with np.load(folder/'evaluation.npz',allow_pickle=False) as z:
                    np.savez_compressed(out/'targets.npz',labels=labels,truth=z['truth'],groups=z['groups'])
                info.update(ready=True,seed=seed,original_rows=len(x),input_adaptation=adaptation,preprocessing=detail)
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
                out.mkdir(parents=True,exist_ok=True);info['error']=str(exc)
                (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            write(out/'info.json',info);result.append(info)
            print('PREPARED',item['directory'],info['ready'],info.get('error'),flush=True)
        write(args.output/'index.json',result)
        record.update(input_manifest_sha256=spec['manifest_sha256'],input_source=spec['source'])
    elif args.stage=='search':
        parent=validate(args.prepared,args.case)
        if parent['plan_sha256']!=record['plan_sha256']:raise ValueError('Frozen search plan required')
        folder=args.prepared/args.case;info=json.loads((folder/'info.json').read_text())
        record.update(prepared_manifest_sha256=digest(args.prepared/'completed.json'),chunk=args.chunk,lambdaC=args.lambdaC)
        if info['ready']:
            if args.chunk=='quick':folds=2;graphs=[0,.001];refs=plan['lambdaC_quick']
            else:
                if args.lambdaC not in plan['lambdaC_union']:raise ValueError('One declared full-grid reference penalty required')
                folds=5;graphs=plan['lambda_graph'];refs=[args.lambdaC]
            seconds=rscript_call('search',author,args.output,info['seed'],[folder.resolve(),folds,plan['cv_max_iter'],
                plan['cv_tolerance'],','.join(map(str,graphs)),','.join(map(str,graphs)),','.join(map(str,refs))],args.rscript)
            rows=csv_rows(args.output/'cv.csv')
            for r in rows:r['folds']=folds
            write(args.output/'candidates.json',rows)
            record.update(ready=True,seconds=seconds,candidates=len(rows),native_cv_fits=len(rows)*folds)
        else:record.update(ready=False,error=info['error'])
    elif args.stage=='finish':
        parent=validate(args.prepared,args.case);folder=args.prepared/args.case
        info=json.loads((folder/'info.json').read_text());rows=[];all_cv=[];parents=[]
        chunks=['c'+str(v).replace('.','p') for v in plan['lambdaC_union']]+['quick']
        for chunk in chunks:
            f=args.search_root/args.case/chunk;m=validate(f)
            if m['plan_sha256']!=record['plan_sha256'] or m['prepared_manifest_sha256']!=digest(args.prepared/'completed.json'):
                raise ValueError('Exact shared prepared panel and search plan required')
            parents.append({'job_id':m['job_id'],'manifest_sha256':digest(f/'completed.json')})
            if m.get('ready'):all_cv.extend(json.loads((f/'candidates.json').read_text()))
        if info['ready']:
            validate_candidates(all_cv,plan)
        cache={}
        for selector in plan['selectors']:
            selection={'selector':selector,'dataset':info['dataset'],'directory':args.case,'fold':info['fold'],'runs':[]}
            try:
                if not info['ready']:raise ValueError(info['error'])
                parameters,chosen=select_parameters(all_cv,selector,plan)
                selection.update(parameters=parameters,cv_score=chosen)
                with np.load(folder/'targets.npz',allow_pickle=False) as z:labels,truth,groups=z['labels'],z['truth'],z['groups']
                for initialization in plan['final_initializations']:
                    key=tuple(parameters.values())+(initialization,)
                    if key not in cache:
                        fitdir=args.output/('fit-'+str(len(cache)))
                        values,valid,detail=fit_prepared(folder,author,fitdir,info['seed']+initialization,parameters,
                            plan['final_max_iter'],plan['final_tolerance'],args.rscript)
                        values={name:q[:info['original_rows']] for name,q in values.items()}
                        cache[key]=(values,valid,detail)
                    values,valid,detail=cache[key];errors={};calibrated={}
                    for name,q in values.items():
                        pred,_=calibrated_prediction(info['dataset'],q,labels,[json.dumps(a.tolist()) for a in labels])
                        calibrated[name]=pred;errors[name]=fraction_mse(pred,truth,groups)
                    selection['runs'].append({'initialization':initialization,'qualified':bool(valid),'MSE':errors['full-rna'] if valid else None,
                                              'fixed_budget_MSE':errors['full-rna'],'readout_MSE':errors,'native':detail})
                    np.savez_compressed(args.output/(selector+'-init'+str(initialization)+'-predictions.npz'),truth=truth,groups=groups,
                                        **{'raw_'+n:q for n,q in values.items()},**{'calibrated_'+n:q for n,q in calibrated.items()})
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
                selection['error']=str(exc);(args.output/(selector+'-error.txt')).write_text(traceback.format_exc(),encoding='utf-8')
            rows.append(selection)
        write(args.output/'results.json',{'info':info,'selectors':rows,'search_parents':parents,'unique_final_fits':len(cache)})
        write(args.output/'all-cv-candidates.json',all_cv)
        record.update(prepared_manifest_sha256=digest(args.prepared/'completed.json'),search_parents=parents)
    else:
        prepared=validate(args.prepared);index=json.loads((args.prepared/'index.json').read_text());cases=[];parents=[]
        for item in index:
            folder=args.fit_root/item['directory'];m=validate(folder)
            if m['plan_sha256']!=record['plan_sha256']:raise ValueError('Exact major-comparison plan required')
            cases.append(json.loads((folder/'results.json').read_text()))
            parents.append({'job_id':m['job_id'],'directory':item['directory'],'manifest_sha256':digest(folder/'completed.json')})
        metrics=[]
        for selector in plan['selectors']:
            for dataset,count in plan['datasets'].items():
                selected=[next(r for r in c['selectors'] if r['selector']==selector) for c in cases if c['info']['dataset']==dataset]
                if len(selected)!=count:raise ValueError('Complete original dataset denominator required')
                initrows=[]
                for initialization in plan['final_initializations']:
                    values=[next((r for r in a['runs'] if r['initialization']==initialization),None) for a in selected]
                    good=[r for r in values if r is not None and r['qualified']]
                    finite=[r for r in values if r is not None]
                    initrows.append({'initialization':initialization,'qualified_folds':len(good),
                        'RMSE':float(np.sqrt(np.mean([r['MSE'] for r in good]))) if len(good)==count else None,
                        'fixed_budget_RMSE':float(np.sqrt(np.mean([r['fixed_budget_MSE'] for r in finite]))) if len(finite)==count else None})
                scores=[r['RMSE'] for r in initrows]
                metrics.append({'selector':selector,'dataset':dataset,'folds':count,'initializations':initrows,
                    'initialization_mean_RMSE':float(np.mean(scores)) if all(s is not None for s in scores) else None,
                    'initialization_sd_RMSE':float(np.std(scores,ddof=1)) if all(s is not None for s in scores) else None})
        write(args.output/'summary.json',{'metrics':metrics,'parents':parents,'paper_updated':False})
        write(args.output/'cases.json',cases)
        record.update(parents=parents,prepared_manifest_sha256=digest(args.prepared/'completed.json'))
    seal(args.output,record)


if __name__=='__main__':main()
