"""Run the unchanged native baseline on existing data under immutable Slurm."""
import argparse,hashlib,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['toy','main','state'],required=True)
    for name in ['input','author','rscript','r-library','output','storage-root']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--dataset',choices=['kang','baron'])
    p.add_argument('--donor');p.add_argument('--state-parent',type=Path);p.add_argument('--parent-sha256')
    p.add_argument('--mode',choices=['native-cohort','reference-auxiliary'],default='native-cohort')
    p.add_argument('--seed',type=int,default=20261214)
    storage=p.add_mutually_exclusive_group()
    storage.add_argument('--compressed-reference',action='store_true')
    storage.add_argument('--dense-reference',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Real fitting requires Slurm snapshot')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.music2_baseline.native import infer,verify_author
    from emfm.evaluation.music2_baseline.contracts import state_roles
    from emfm.evaluation.music2_baseline.study import digest,write,seal,validate_parent,actual_auxiliary,find_original
    from emfm.models.deconvolution_baselines import fraction_mse
    code=Path(__file__).resolve().parents[2];plan_path=code/'configs/music2-baseline-v1.json'
    plan=json.loads(plan_path.read_text());verify_author(a.author,plan)
    a.output.mkdir(parents=True,exist_ok=False)
    record={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'kind':a.kind,'plan_sha256':digest(plan_path),'author_revision':plan['revision'],'seed':a.seed,
            'compressed_sparse_reference':a.compressed_reference,
            'dense_reference':a.dense_reference,
            'RNA_readout_assumption':'Original-panel source mean cell RNA yields transfer to query, including case condition',
            'native_cell_fractions_separately_retained':True,'phenotype_or_truth_used_for_inference':False}
    write(a.output/'config.json',record)
    kw={'author':a.author,'rscript':a.rscript,'r_library':a.r_library,'seed':a.seed,
        'compressed_reference':a.compressed_reference,'dense_reference':a.dense_reference}
    if a.kind=='toy':
        rng=np.random.default_rng(34);types=np.repeat([0,1],18);donors=np.tile(np.repeat(['a','b','c'],6),2)
        means=np.column_stack([np.r_[np.full(15,100),np.full(15,10)],np.r_[np.full(15,10),np.full(15,100)]])
        source=sparse.csr_matrix(np.stack([rng.poisson(means[:,t]) for t in types]))
        weights=np.column_stack([np.linspace(.1,.9,12),np.linspace(.9,.1,12)])
        profile=np.column_stack([np.asarray(source[types==t].mean(0)).ravel() for t in [0,1]])
        queries=rng.poisson((profile@weights.T).T*100).astype(float)
        ids=['toy'+str(i) for i in range(12)];roles=['control']*6+['case']*6
        for method in ['music','music2']:
            cell,rna,detail=infer(source,types,donors,queries,ids,roles,2,mode=method,output=a.output/method,**kw)
            if cell.shape!=(12,2) or not np.isfinite(rna).all():raise ValueError('Native synthetic integration failed')
            write(a.output/(method+'-toy.json'),{'detail':detail,'finite_complete':True})
        seal(a.output,record);return
    state_plan=json.loads((code/'configs/deconvolution-state-mixture-v1.json').read_text())
    spec=state_plan['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    rows=[]
    if a.kind=='main':
        if not a.dataset:p.error('Main task requires original biological dataset')
        for item in [r for r in index if r['dataset']==a.dataset]:
            entry={'dataset':a.dataset,'fold':item['fold'],'case':item['directory'],'method':'MuSiC-source-RNA','qualified':False}
            folder=a.input/item['directory']
            try:
                with np.load(folder/'input.npz',allow_pickle=False) as z:
                    y=z['queries'];types=z['source_types'];donors=z['source_groups']
                source=sparse.load_npz(folder/'source-counts.npz')
                excluded=item['original_case_audit'].get('donor')
                cell,rna,detail=infer(source,types,donors,y,item['query_ids'],['control']*len(y),len(item['components']),
                    mode='music',excluded=excluded,output=a.output/item['directory'],**kw)
                with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth,groups=z['truth'],z['groups']
                if item['calibration_rows']!=0:raise ValueError('Biological fold must not receive calibration labels')
                entry.update(qualified=True,MSE=float(fraction_mse(rna,truth,groups)),
                             native_cell_fraction_MSE_descriptive_only=float(fraction_mse(cell,truth,groups)),detail=detail)
            except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:entry['error']=type(exc).__name__+': '+str(exc)
            rows.append(entry);write(a.output/'folds.json',rows);print('MUSIC_ORIGINAL_FOLD',a.dataset,item['fold'],entry['qualified'],flush=True)
        expected={'kang':16,'baron':4}[a.dataset]
        if len(rows)!=expected:raise ValueError('Every original fold required')
        complete=all(r['qualified'] for r in rows)
        write(a.output/'summary.json',{'dataset':a.dataset,'expected':expected,'qualified':sum(r['qualified'] for r in rows),
            'RMSE':float(np.sqrt(np.mean([r['MSE'] for r in rows]))) if complete else None,
            'method':'MuSiC initial step, not MuSiC2','cell_fraction_error_not_RNA_accuracy':True})
    else:
        if not a.donor or a.state_parent is None or not a.parent_sha256:p.error('Pinned original donor-state parent required')
        parent=validate_parent(a.state_parent,a.parent_sha256)
        if parent['donor']!=a.donor or parent['protocol_sha256']!=digest(code/'configs/deconvolution-state-mixture-v1.json'):
            raise ValueError('Exact original donor/protocol required')
        item=next(r for r in index if r['dataset']=='kang' and r['original_case_audit']['donor']==a.donor
                  and r['original_case_audit']['condition']=='ctrl')
        folder=a.input/item['directory']
        with np.load(folder/'input.npz',allow_pickle=False) as z:types,donors=z['source_types'],z['source_groups']
        source=sparse.load_npz(folder/'source-counts.npz')
        generation=json.loads((a.state_parent/'generation.json').read_text())
        with np.load(a.state_parent/'query-counts.npz',allow_pickle=False) as z:y=z['counts'].copy()
        from emfm.evaluation.dssc_major.workflow import original_state_rows
        with np.load(a.state_parent/'query-counts.npz',allow_pickle=False) as z:original_state_rows(generation,y,z['generator_qualified'])
        roles=state_roles(generation).tolist();ids=['query_'+str(i) for i in range(25)]
        batches=y;batch_ids=ids.copy();batch_roles=roles.copy();aux_detail=None
        if a.mode=='reference-auxiliary':
            raw_spec=state_plan['parents']['raw'];main_spec=state_plan['parents']['main-biology']
            raw=find_original(a.storage_root,raw_spec['category'],raw_spec['manifest_sha256'])
            original=find_original(a.storage_root,main_spec['category'],main_spec['manifest_sha256'])
            validate_parent(raw,raw_spec['manifest_sha256']);validate_parent(original,main_spec['manifest_sha256'])
            cases=json.loads((original/'cases.json').read_text())
            case=next(r for r in cases if r['dataset']=='kang' and r['case_id']==item['fold'])
            if hashlib.sha256(np.asarray(case['genes'],dtype='<i8').tobytes()).hexdigest()!=item['original_case_audit']['gene_positions_sha256']:
                raise ValueError('Unchanged original gene positions required')
            matrix=sparse.load_npz(raw/'counts-cells-by-genes.npz');meta=pd.read_csv(raw/'metadata.csv.gz')
            fields=json.loads((code/'configs/deconvolution-program-screen-labeled-v2.json').read_text())['metadata_fields']
            d=meta[fields['donor']].astype(str).to_numpy();c=meta[fields['condition']].astype(str).to_numpy();t=meta[fields['type']].astype(str).to_numpy()
            training=item['original_case_audit']['source_donors'];stim={}
            if str(a.donor) in training:raise ValueError('No heldout donor in auxiliary pools')
            for donor in training:
                ctrl_rows=(d==donor)&(c=='ctrl')&np.isin(t,item['components'])
                ctrl=np.asarray(matrix[ctrl_rows][:,case['genes']].sum(0)).ravel()
                np.testing.assert_array_equal(ctrl,np.asarray(source[np.asarray(donors,str)==donor].sum(0)).ravel())
                selected=(d==donor)&(c=='stim')&np.isin(t,item['components'])
                stim[donor]=np.asarray(matrix[selected][:,case['genes']].sum(0)).ravel()
            aux,ai,ar,totals=actual_auxiliary(source,types,donors,stim,training,float(np.median(y.sum(1))))
            batches=np.vstack([y,aux]);batch_ids+=ai;batch_roles+=ar
            aux_detail={'donors':training,'original_pool_totals':totals,'scaled_to_query_library_total':float(np.median(y.sum(1))),
                        'source_stimulated_expression_used':True,'evaluated_new_queries':0}
        try:
            cell,rna,detail=infer(source,types,donors,batches,batch_ids,batch_roles,len(item['components']),
                mode='music2',excluded=a.donor,output=a.output/'native',**kw)
            qualified=bool(detail['native_convergence'])
            for i,old in enumerate(generation):
                truth=np.asarray(old['truth'],float)
                rows.append({**{k:old[k] for k in ['scenario','strength','noise_seed','counts_sha256','truth','actual_type_counts']},
                    'donor':a.donor,'method':'MuSiC2-'+a.mode,'seed':a.seed,'prediction':rna[i].tolist(),
                    'native_cell_fraction':cell[i].tolist(),'MSE':float(np.mean((rna[i]-truth)**2)),
                    'native_budget_output_valid':True,'stationarity_qualified':qualified,'query_truth_used_for_inference':False})
            write(a.output/'fit-summary.json',{'detail':detail,'auxiliary':aux_detail,'original_queries':25,
                'control_rows':batch_roles.count('control'),'case_rows':batch_roles.count('case')})
        except (ValueError,RuntimeError,OSError,FloatingPointError) as exc:
            write(a.output/'failure.json',{'error':type(exc).__name__+': '+str(exc),'donor':a.donor,'mode':a.mode,'expected_queries':25})
            for old in generation:rows.append({'donor':a.donor,'method':'MuSiC2-'+a.mode,'seed':a.seed,
                'strength':old['strength'],'noise_seed':old['noise_seed'],'MSE':None,'prediction':None,
                'stationarity_qualified':False,'native_budget_output_valid':False})
        write(a.output/'query-results.json',rows)
        record.update(donor=a.donor,mode=a.mode,parent_manifest_sha256=a.parent_sha256,original_queries_replayed=25)
    seal(a.output,record)

if __name__=='__main__':main()
