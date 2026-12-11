"""Slurm-only independent biological endpoints after frozen composition fits."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit-directory',type=Path,required=True)
    p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual downstream statistics require Slurm')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.downstream_applications.design import nested_subject_subsets
    from emfm.evaluation.downstream_applications.statistics import correlation, partial_correlation, oof_flow, paired_error, bh_adjust
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    root=a.fit_directory;done=json.loads((root/'completed.json').read_text())
    assert done['complete'] and not done['phenotypes_used_for_model_fitting']
    for name,item in done['artifacts'].items():
        path=root/name
        assert path.stat().st_size==item['size'] and sha256_file(path)==item['sha256'],name
    plan=done['plan'];case=done['case'];metadata=json.loads((root/'metadata.json').read_text())
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=32*2**20,scratch_bytes=64*2**20)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
    def number(v):
        if v is None or str(v).strip().lower() in ['','na','nan','null']:return np.nan
        x=float(v)
        if not np.isfinite(x):raise ValueError('Nonfinite observed phenotype')
        return x
    config={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'case':case,'reference_scope':done['reference_scope'],'parent_fit_sha256':sha256_file(root/'completed.json'),
        'parent_fit_source':done['source_commit'],'parent_fit_job':done['job_id'],'plan':plan,'storage':storage,
        'primary_setting':'1000 genes, all eligible independent subjects',
        'uncertainty':'2000 paired independent-subject bootstrap resamples; subsets are not independent replications'}
    write('config.json',config)
    if case=='blood':
        ids=[r['GSM_rna'] for r in metadata];subjects=[r['Subject'] for r in metadata]
        phenotype=np.asarray([number(r['Age']) for r in metadata]);valid=np.isfinite(phenotype)
        assert valid.all() and len(ids)==156
        sizes=plan['blood']['sample_sizes']
        with np.load(root/'independent-flow.npz',allow_pickle=False) as z:
            assert z['sample_ids'].tolist()==ids
            flow=z['observed_flow'];target_names=z['target_names'].tolist()
        role_path=Path(plan['blood']['input_directory'])/'donor-roles.json'
        roles=json.loads(role_path.read_text());lookup={s:i for i,s in enumerate(ids)};folds=np.full(len(ids),-1)
        for fold,role in enumerate(roles):
            for s in role['query']:
                assert folds[lookup[s]]==-1;folds[lookup[s]]=fold
        assert np.all(folds>=0)
        primary_targets=['NK cells','T cells','T cells CD8']
        truth_effects=[{'endpoint':name,'expected_age_direction':direction,
            'flow_age':correlation(flow[:,target_names.index(name)],phenotype)}
            for name,direction in zip(primary_targets,plan['blood']['expected_age_directions'])]
        write('independent-flow-age.json',truth_effects)
    else:
        ids=[r['sample_id'] for r in metadata];subjects=[r['SubjectName'] for r in metadata]
        phenotype=np.asarray([number(r['hba1c']) for r in metadata]);valid=np.isfinite(phenotype)
        assert valid.sum()==77 and len(ids)==89
        sizes=[26,52,77]
        gender={'Male':1.,'Female':0.}
        covariates=np.asarray([[number(r['age']),number(r['bmi']),gender[r['gender']]] for r in metadata])
        assert np.isfinite(covariates).all()
    assert len(set(subjects))==len(subjects) and len(set(ids))==len(ids)
    eligible=[s for s,keep in zip(subjects,valid) if keep]
    subsets=nested_subject_subsets(eligible,sizes,seed=plan['seed']);write('subject-subsets.json',subsets)
    results=[];paired=[]
    for panel in plan['gene_panels']:
        with np.load(root/('panel-'+str(panel)+'-predictions.npz'),allow_pickle=False) as z:
            predictions={k:z[k] for k in z.files}
        assert predictions['sample_ids'].tolist()==ids
        types=predictions['type_names'].tolist()
        methods=[k for k in predictions if k not in ['sample_ids','type_names'] and not k.endswith('__qualified')]
        for n in sizes:
            subset=set(subsets[str(n)]);selected=np.asarray([i for i,s in enumerate(subjects) if s in subset])
            assert len(selected)==n
            calibrated={};mean=None
            for method in methods:
                qualified=predictions[method+'__qualified'][selected]
                header={'case':case,'reference_scope':done['reference_scope'],'panel':panel,'n':n,'method':method,
                        'primary':panel==1000 and n==sizes[-1],'eligible':bool(qualified.all()),'qualified_subjects':int(qualified.sum())}
                if not qualified.all():results.append({**header,'status':'incomplete_fits_no_subset_score'});continue
                q=predictions[method][selected]
                assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1,atol=1e-8)
                if case=='pancreas':
                    beta=q[:,types.index('beta')];hba=phenotype[selected]
                    results.append({**header,'endpoint':'beta_RNA_vs_HbA1c','expected_direction':-1,
                        'spearman':correlation(beta,hba,rank=True),'pearson':correlation(beta,hba),
                        'adjusted_spearman':partial_correlation(beta,hba,covariates[selected],rank=True),
                        'adjusted_pearson':partial_correlation(beta,hba,covariates[selected])})
                else:
                    pred,mean=oof_flow(q,flow[selected],folds[selected]);calibrated[method]=pred
                    raw={'NK cells':q[:,types.index('NK cells')],
                         'T cells':q[:,types.index('T cells CD4')]+q[:,types.index('T cells CD8')],
                         'T cells CD8':q[:,types.index('T cells CD8')]}
                    group=[]
                    for name,direction in zip(primary_targets,plan['blood']['expected_age_directions']):
                        target=target_names.index(name);observed=flow[selected,target]
                        group.append({**header,'endpoint':name,'expected_direction':direction,
                            'RNA_age':correlation(raw[name],phenotype[selected]),
                            'OOF_flow_age':correlation(pred[:,target],phenotype[selected]),
                            'independent_flow_concordance':correlation(pred[:,target],observed),
                            'measured_flow_age':correlation(observed,phenotype[selected])})
                    ps=[r['OOF_flow_age']['p'] for r in group]
                    if all(v is not None for v in ps):
                        for r,adj in zip(group,bh_adjust(ps)):r['OOF_flow_age']['q_three_primary_endpoints']=float(adj)
                    results.extend(group)
            if case=='blood' and 'GPGA' in calibrated:
                for method,pred in {**calibrated,'training-mean':mean}.items():
                    if method!='GPGA':paired.append({'panel':panel,'n':n,'control':method,
                        'primary':panel==1000 and n==sizes[-1],**paired_error(calibrated['GPGA'],pred,flow[selected])})
        write('application-results.json',results);write('paired-flow-errors.json',paired)
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}
    write('completed.json',{**config,'complete':True,'artifacts':artifacts,'results':len(results),
        'positive_result_certified':False,'scope':'Endpoint estimates require scientific interpretation; no automatic success claim'})
    for row in results:
        if row['primary']:print('PRIMARY_ENDPOINT',json.dumps(row),flush=True)
    for row in paired:
        if row['primary']:print('PRIMARY_PAIRED_FLOW',json.dumps(row),flush=True)
    print('COMPLETE',str(out),flush=True)


if __name__=='__main__':main()
