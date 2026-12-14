"""Complete frozen-task MuSiC-family fits; no clinical outcomes enter inference."""
import argparse,json,os,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['toy','main','clinical','state'],required=True)
    for name in ['input','author','rscript','r-library','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--method',choices=['music','music2-t','music2-legacy'],default='music')
    p.add_argument('--dataset',choices=['kang','baron','cellbench','gse220605'])
    p.add_argument('--seed',type=int,default=20261214)
    p.add_argument('--parent',type=Path);p.add_argument('--parent-sha256');p.add_argument('--donor')
    p.add_argument('--design',choices=['cohort','individual','native-conditions'],default='cohort')
    p.add_argument('--case-probe-policy',choices=['structural','always','none'],default='structural')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Immutable Slurm required')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from emfm.evaluation.music_major.native import infer
    from emfm.evaluation.music_major.contracts import complete_summary,extend_arrays
    from emfm.evaluation.music2_baseline.study import seal,write,digest,validate_parent
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.study import calibrated_prediction
    from emfm.models.deconvolution_baselines import fraction_mse
    a.output.mkdir(parents=True,exist_ok=False)
    code=Path(__file__).resolve().parents[2]
    config={'kind':a.kind,'method':a.method,'seed':a.seed,'dataset':a.dataset,'donor':a.donor,
        'design':a.design,'case_probe_policy':a.case_probe_policy,'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'job_id':os.environ['SLURM_JOB_ID'],'plan_sha256':digest(code/'configs/music-major-v1.json'),
        'parent':str(a.parent),'parent_sha256':a.parent_sha256,'phenotypes_or_evaluation_truth_used_for_inference':False}
    write(a.output/'config.json',config)
    kw=dict(author=a.author,rscript=a.rscript,r_library=a.r_library,seed=a.seed,mode=a.method,
            design=a.design,case_probe_policy=a.case_probe_policy)
    if a.kind=='toy':
        rng=np.random.default_rng(34);types=np.repeat([0,1],18);groups=np.tile(np.repeat(['a','b','c'],6),2)
        means=np.column_stack([np.r_[np.full(15,100),np.full(15,10)],np.r_[np.full(15,10),np.full(15,100)]])
        source=sparse.csr_matrix(np.stack([rng.poisson(means[:,t]) for t in types]))
        weights=np.column_stack([np.linspace(.1,.9,12),np.linspace(.9,.1,12)])
        profiles=np.column_stack([np.asarray(source[types==t].mean(0)).ravel() for t in [0,1]])
        query=rng.poisson((profiles@weights.T).T*100).astype(float);ids=['toy'+str(i) for i in range(12)]
        shared=dict(author=a.author,rscript=a.rscript,r_library=a.r_library)
        answers={}
        for cache in [False,True]:
            for mode in ['music','music2-t']:
                name=mode+'-cache-'+str(cache)
                answers[name]=infer(source,types,groups,query,ids,2,mode=mode,cache_basis=cache,output=a.output/name,**shared)
                if not answers[name][1].all():raise ValueError('Native toy incomplete: '+name)
        for mode in ['music','music2-t']:
            np.testing.assert_allclose(answers[mode+'-cache-False'][0],answers[mode+'-cache-True'][0],atol=1e-12,rtol=0)
        lib=infer(source,types,groups,query,ids,2,mode='music',unit='RNA-library',output=a.output/'RNA-library',**shared)
        if not lib[1].all():raise ValueError('Actual-library working adapter failed')
        large=infer(source,types,groups,query,ids,2,mode='music2-t',seed=20261214+2147483647,
            output=a.output/'uint32-seed',**shared)
        if not large[1].all():raise ValueError('uint32 seed conversion failed before native fitting')
        np.testing.assert_allclose(large[0],answers['music2-t-cache-True'][0],atol=1e-12,rtol=0)
        write(a.output/'summary.json',{'native_functions_finite':True,'cache_direct_equivalence_atol':1e-12,
            'RNA_library_finite':True,'uint32_seed_equivalent_to_normalized_seed':True,'author_files_unchanged_verified':True})
        seal(a.output,config);return
    spec=json.loads((code/'configs/deconvolution-state-mixture-v1.json').read_text())['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    rows=[]
    if a.kind=='main':
        if not a.dataset:p.error('Dataset required')
        for item in [r for r in index if r['dataset']==a.dataset]:
            folder=a.input/item['directory'];entry={'fold':item['fold'],'dataset':a.dataset,'method':a.method,'seed':a.seed,
                'budget_valid':False,'author_stopped':False,'MSE':None,'case':item['directory']}
            try:
                with np.load(folder/'input.npz',allow_pickle=False) as z:
                    y=z['queries'];types=z['source_types'];groups=z['source_groups'];labels=z['calibration_labels']
                source=sparse.load_npz(folder/'source-counts.npz')
                unit='single-cell' if a.dataset in ['kang','baron'] else 'RNA-library'
                q,valid,stop,detail=infer(source,types,groups,y,item['query_ids'],len(item['components']),unit=unit,
                    excluded=item['original_case_audit'].get('donor') if unit=='single-cell' else None,
                    output=a.output/item['directory'],**kw)
                pred,gain=calibrated_prediction(a.dataset,q,labels,[json.dumps(r.tolist(),separators=(',',':')) for r in labels])
                with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth,evgroups=z['truth'],z['groups']
                ok=bool(valid.all())
                entry.update(budget_valid=ok,author_stopped=bool(stop.all() and ok),
                    MSE=float(fraction_mse(pred,truth,evgroups)) if ok else None,detail=detail,
                    source_unit=unit,calibration_rows=len(labels),evaluation_rows=len(truth))
                np.savez_compressed(a.output/(item['directory']+'-predictions.npz'),prediction=pred,raw=q,truth=truth,
                    ids=np.asarray(item['query_ids'][len(labels):]),budget_valid=valid,author_stopped=stop)
                write(a.output/(item['directory']+'-calibration.json'),gain)
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
                entry['error']=type(exc).__name__+': '+str(exc)
                (a.output/(item['directory']+'-error.txt')).write_text(traceback.format_exc())
            rows.append(entry);write(a.output/'folds.json',rows)
            print('MUSIC_MAJOR_FOLD',a.method,a.dataset,item['fold'],entry['budget_valid'],flush=True)
        write(a.output/'summary.json',complete_summary(rows,{'kang':16,'baron':4,'cellbench':8,'gse220605':6}[a.dataset]))
    elif a.kind=='clinical':
        if a.parent is None or not a.parent_sha256:p.error('Frozen original clinical parent required')
        parent=validate_parent(a.parent,a.parent_sha256)
        oldmeta=json.loads((a.parent/'metadata.json').read_text());case=parent['case'];scope=parent['reference_scope']
        clinical_plan=json.loads((code/'configs/downstream-applications-v1.json').read_text())
        if case=='blood':
            raw=Path(clinical_plan['blood']['input_directory'])
            with np.load(raw/'axes.npz',allow_pickle=False) as z:
                genes=z['gene_ids'];refgenes=z['reference_gene_ids'];ids=z['sample_ids'];
                labels=z['component_names'][z['reference_components']];refids=z['reference_sample_ids']
            query=sparse.load_npz(raw/'rna-counts.npz');source=sparse.load_npz(raw/'reference-counts.npz')
            groups=refids.copy();unit='RNA-library'
        else:
            raw=a.parent.parent/'discovery-v1'
            with np.load(raw/'bulk-axes.npz',allow_pickle=False) as z:genes=z['gene_ids'];ids=z['sample_ids']
            with np.load(raw/'reference-axes.npz',allow_pickle=False) as z:refgenes=z['gene_ids'];refids=z['sample_ids']
            refmeta=pd.read_csv(raw/'reference-metadata.tsv',sep='\t',dtype=str,keep_default_na=False)
            if refmeta['sample_id'].tolist()!=refids.tolist():raise ValueError('Original reference row order required')
            labels=refmeta['cellType'].to_numpy();groups=refmeta['SubjectName'].to_numpy();unit='single-cell'
            query=sparse.load_npz(raw/'bulk-counts.npz');source=sparse.load_npz(raw/'reference-counts.npz')
        xi={str(g):i for i,g in enumerate(genes)};ri={str(g):i for i,g in enumerate(refgenes)}
        for panel in [500,1000,2000]:
            entry={'panel':panel,'method':a.method,'seed':a.seed,'budget_valid':False,'author_stopped':False}
            with np.load(a.parent/('panel-'+str(panel)+'-predictions.npz'),allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
            with np.load(a.parent/('panel-'+str(panel)+'-geometry.npz'),allow_pickle=False) as z:panelgenes=z['gene_ids'].copy()
            np.testing.assert_array_equal(ids,old['sample_ids'])
            names=old['type_names'].tolist();mask=np.isin(labels,names);t=np.asarray([names.index(v) for v in labels[mask]])
            y=query[:,[xi[str(g)] for g in panelgenes]].toarray();x=source[mask][:,[ri[str(g)] for g in panelgenes]]
            try:
                q,valid,stop,detail=infer(x,t,groups[mask],y,ids,len(names),unit=unit,
                    output=a.output/('panel-'+str(panel)),**kw)
                entry.update(budget_valid=bool(valid.all()),author_stopped=bool(stop.all() and valid.all()),
                    finite_subjects=int(valid.sum()),stopped_subjects=int((stop&valid).sum()),subjects=len(ids),detail=detail)
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
                q=np.full((len(ids),len(names)),np.nan);valid=np.zeros(len(ids),bool)
                entry.update(error=type(exc).__name__+': '+str(exc),subjects=len(ids),finite_subjects=0,stopped_subjects=0)
                (a.output/('panel-'+str(panel)+'-error.txt')).write_text(traceback.format_exc())
            method='MuSiC' if a.method=='music' else 'MuSiC2-T-reference-controls'
            arrays=extend_arrays(old,{method:(q,valid)})
            np.savez_compressed(a.output/('panel-'+str(panel)+'-predictions.npz'),**arrays)
            rows.append(entry);write(a.output/'fit-summary.json',rows);print('MUSIC_MAJOR_CLINICAL',case,scope,entry,flush=True)
        write(a.output/'metadata.json',oldmeta)
        config.update(case=case,reference_scope=scope,plan=parent['plan'],phenotypes_used_for_model_fitting=False)
        if case=='blood':
            import shutil
            shutil.copyfile(a.parent/'independent-flow.npz',a.output/'independent-flow.npz')
    else:
        if a.parent is None or not a.parent_sha256 or not a.donor:p.error('Frozen original state parent required')
        parent=validate_parent(a.parent,a.parent_sha256)
        if parent['donor']!=a.donor:raise ValueError('Original donor parent required')
        item=next(r for r in index if r['dataset']=='kang' and r['original_case_audit'].get('donor')==a.donor
                  and r['original_case_audit']['condition']=='ctrl')
        folder=a.input/item['directory'];generation=json.loads((a.parent/'generation.json').read_text())
        with np.load(folder/'input.npz',allow_pickle=False) as z:types=z['source_types'];groups=z['source_groups']
        source=sparse.load_npz(folder/'source-counts.npz')
        with np.load(a.parent/'query-counts.npz',allow_pickle=False) as z:y=z['counts'].copy()
        from emfm.evaluation.music2_baseline.contracts import state_roles
        from emfm.evaluation.dssc_major.workflow import original_state_rows
        with np.load(a.parent/'query-counts.npz',allow_pickle=False) as z:original_state_rows(generation,y,z['generator_qualified'])
        roles=state_roles(generation).tolist() if a.design=='native-conditions' else None
        try:
            q,valid,stop,detail=infer(source,types,groups,y,['query_'+str(i) for i in range(len(y))],len(item['components']),
                unit='single-cell',excluded=a.donor,roles=roles,balance_library=a.design!='native-conditions',
                output=a.output/'native',**kw)
            write(a.output/'fit-summary.json',detail)
        except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
            q=np.full((len(y),len(item['components'])),np.nan);valid=np.zeros(len(y),bool);stop=valid.copy()
            write(a.output/'failure.json',{'error':type(exc).__name__+': '+str(exc)})
        for i,old in enumerate(generation):
            rows.append({**old,'donor':a.donor,'method':a.method,'seed':a.seed,'design':a.design,
                'prediction':q[i].tolist() if valid[i] else None,'native_budget_output_valid':bool(valid[i]),
                'stationarity_qualified':bool(stop[i] and valid[i]),
                'MSE':float(np.mean((q[i]-np.asarray(old['truth']))**2)) if valid[i] else None})
        write(a.output/'query-results.json',rows)
    seal(a.output,config)


if __name__=='__main__':main()
