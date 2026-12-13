"""One fresh original-fold GPGA or DSSC process; no scientific result cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','main-parent','main-fit','prepared','source-cache','rscript','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--method',choices=['GPGA','DSSC'],required=True)
    p.add_argument('--mode',choices=['cold-full','fixed-query'],required=True)
    p.add_argument('--search-mode',choices=['full','certified-pcc'],default='full')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual timing workload requires immutable Slurm execution')
    import numpy as np
    from emfm.evaluation.efficiency.statistical import load_fold
    from emfm.evaluation.efficiency.telemetry import StageRecorder
    from emfm.evaluation.external_baselines.study import calibrated_prediction
    from emfm.evaluation.dssc_baseline.adapter import verified_author
    from emfm.evaluation.dssc_baseline.anchors import inference_batch
    from emfm.evaluation.dssc_major.core import prepare_arrays,select_parameters,fit_prepared
    from emfm.evaluation.dssc_major.workflow import full_search
    from emfm.evaluation.dssc_major.efficiency import gpga_geometry,gpga_query_batch
    from run import write
    code=Path(__file__).resolve().parents[2]
    plan=json.loads((code/'configs/dssc-major-v1.json').read_text());base=json.loads((code/plan['base_protocol']).read_text())
    model=json.loads((code/'configs/deconvolution-count-supported-programs-v1.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False);recorder=StageRecorder()
    with recorder.stage('source_input_and_environment'):
        index=json.loads((a.input/'folds.json').read_text());item=next(r for r in index if r['directory']==a.case)
        data,source=load_fold(a.input,item)
        seed=int.from_bytes(hashlib.sha256((str(base['seed'])+'|'+item['dataset']+'|'+item['fold']).encode()).digest()[:4],'big')
        if a.method=='DSSC':author=verified_author(a.source_cache,json.loads((code/base['author_manifest']).read_text()))
    if a.method=='GPGA':
        with recorder.stage('source_structure_learning' if a.mode=='cold-full' else 'resident_source_structure_load'):
            reference,parts=gpga_geometry(a.main_parent,item,data,source,model,learn=a.mode=='cold-full')
        count=1 if a.mode=='cold-full' else 6;calls=[]
        for i in range(count):
            label='cold_query' if a.mode=='cold-full' else 'warmup_query' if i==0 else 'warm_query_'+str(i)
            with recorder.stage(label):
                q,valid=gpga_query_batch(data['queries'],reference,parts,model,fractional=item['dataset']=='gse220605')
            calls.append({'label':label,'stationary':bool(valid.all()),'native_budget_output_valid':bool(valid.all()),
                          'answer_cache_used':False,'query_rows':len(q)})
    else:
        search=None
        if a.mode=='cold-full':
            with recorder.stage('source_anchor_and_query_support_preprocessing'):
                batch,adaptation=inference_batch(item['dataset'],data['queries'],source,data['source_types'],data['source_groups'],
                    len(item['components']),seed,base,item.get('original_case_audit'))
                prepared=a.output/'prepared'
                prepare_arrays(batch,source,data['source_types'],len(item['components']),base['preprocessing'],author,prepared,seed,a.rscript)
            with recorder.stage('query_dependent_paper_grid_cv'):
                if a.search_mode=='full':
                    rows,search=full_search(prepared,author,a.output/'search',seed,plan,a.rscript,paper_only=True)
                else:
                    from emfm.evaluation.dssc_major.certified import certified_pcc_search
                    rows,search=certified_pcc_search(prepared,author,a.output/'search',seed,plan,a.rscript,selectors=('paper-pcc',))
                params,chosen=select_parameters(rows,'paper-pcc',plan)
        else:
            prepared=a.prepared/a.case
            s=json.loads((a.main_fit/a.case/'results.json').read_text())
            chosen=next(r for r in s['selectors'] if r['selector']=='paper-pcc');params=chosen['parameters']
        count=1 if a.mode=='cold-full' else 6;calls=[]
        for i in range(count):
            label='cold_query' if a.mode=='cold-full' else 'warmup_query' if i==0 else 'warm_query_'+str(i)
            with recorder.stage(label):
                values,stationary,native=fit_prepared(prepared,author,a.output/('solve-'+str(i)),seed,params,
                    plan['final_max_iter'],plan['final_tolerance'],a.rscript)
                q=values['full-rna'][:len(data['queries'])];valid=np.ones(len(q),bool)
            calls.append({'label':label,'stationary':stationary,'native_budget_output_valid':True,
                          'answer_cache_used':False,'query_rows':len(q),'parameters':params,'iterations':native['iterations']})
        write(a.output/'cv-budget.json',{'search':search,'search_mode':a.search_mode,
            'scope':'Paper-grid criterion only; full grid or exact source-score ceiling certificate, no code extra endpoint/quick sensitivity'})
    with recorder.stage('original_calibration'):
        prediction,gain=calibrated_prediction(item['dataset'],q,data['calibration_labels'],
            [json.dumps(row.tolist()) for row in data['calibration_labels']])
    np.savez_compressed(a.output/'predictions.npz',prediction=prediction,raw_prediction=q,valid=valid,
                        query_ids=np.asarray(item['query_ids']))
    write(a.output/'timing.json',{'dataset':item['dataset'],'case':a.case,'method':a.method,'mode':a.mode,
        'search_mode':a.search_mode,'cv_budget':search if a.method=='DSSC' else None,
        'stages':recorder.records,'calls':calls,'all_original_query_rows':len(q),'query_truth_loaded':False,
        'fixed_query_scope':'Repeated fresh fits at fixed input, source structure and hyperparameters; CV excluded and reported separately',
        'R_process_startup_charged':a.method=='DSSC','reference_program_learning_charged':a.mode=='cold-full',
        'original_GPGA_structure_replayed':a.method=='GPGA','BLAS_threads':os.environ.get('OPENBLAS_NUM_THREADS')})


if __name__=='__main__':main()
