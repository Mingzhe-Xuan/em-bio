"""Exploratory real-query-count control on the unchanged measured-state grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','parent','output','source-cache','rscript']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-sha256',required=True);p.add_argument('--donor',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual source tuning and controlled query fitting require immutable Slurm execution')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))<6:raise ValueError('Six bounded native CV workers require at least6 Slurm CPUs')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.dssc_baseline.adapter import verified_author
    from emfm.evaluation.dssc_major.core import prepare_arrays,fit_prepared,select_parameters
    from emfm.evaluation.dssc_major.workflow import source_tuning_anchors,fixed_panel_batch,full_search,original_state_rows
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from run import digest,write,seal
    code=Path(__file__).resolve().parents[2];pp=code/'configs/dssc-major-v1.json';plan=json.loads(pp.read_text())
    base=json.loads((code/plan['base_protocol']).read_text());spec=base['input']
    done=json.loads((a.parent/'completed.json').read_text())
    validated_method_run(a.parent,Path('logs/job-'+done['job_id']+'-status.json'),done['source_commit'],a.parent_sha256)
    if done['donor']!=a.donor or done['protocol_sha256']!=digest(code/'configs/deconvolution-state-mixture-v1.json'):
        raise ValueError('Exact original donor/measurement split required')
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    matches=[r for r in index if r['dataset']=='kang' and r['original_case_audit']['donor']==a.donor
             and r['original_case_audit']['condition']=='ctrl']
    if len(matches)!=1:raise ValueError('One original control source/query fold required')
    item=matches[0];audit=item['original_case_audit'];old=json.loads((a.parent/'input-audit.json').read_text())
    if old['gene_positions_sha256']!=audit['gene_positions_sha256'] or old['training_donors']!=audit['source_donors']:
        raise ValueError('Unchanged gene/source identities required')
    folder=a.input/item['directory']
    with np.load(folder/'input.npz',allow_pickle=False) as z:types,groups=z['source_types'],z['source_groups']
    source=sparse.load_npz(folder/'source-counts.npz')
    generation=json.loads((a.parent/'generation.json').read_text())
    with np.load(a.parent/'query-counts.npz',allow_pickle=False) as z:
        y=z['counts'].copy();original_state_rows(generation,y,z['generator_qualified'])
    if y.shape[1]!=item['genes']:raise ValueError('Exact original gene axis required')
    author=verified_author(a.source_cache,json.loads((code/base['author_manifest']).read_text()))
    seed=int.from_bytes(hashlib.sha256((str(base['seed'])+'|controlled-query|'+a.donor).encode()).digest()[:4],'big')
    a.output.mkdir(parents=True,exist_ok=False)
    record={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'donor':a.donor,'original_queries_replayed':25,'parent_manifest_sha256':a.parent_sha256,
        'plan_sha256':digest(pp),'exploratory_after_native_cohort_results':True,'paper_updated':False,
        'query_truth_used_for_inference':False,'real_query_counts_used_for_tuning':0,
        'query_count_policy':'one vs25 real queries, exactly same32reference anchors/panel/source-only chosen parameters'}
    write(a.output/'config.json',record)
    anchors,detail=source_tuning_anchors(source,types,groups,len(item['components']),seed,audit)
    template=a.output/'source-tuning-panel'
    prepare_arrays(anchors,source,types,len(item['components']),base['preprocessing'],author,template,seed,a.rscript)
    cv,search=full_search(template,author,a.output/'source-only-search',seed,plan,a.rscript,paper_only=True)
    parameters,score=select_parameters(cv,'paper-pcc',plan)
    np.savez_compressed(a.output/'reference-only-anchors.npz',anchors=anchors)
    rows=[];fits=[]
    cohort=fixed_panel_batch(template,np.concatenate([y,anchors]),a.output/'cohort-panel')
    singles=[fixed_panel_batch(template,np.concatenate([x[None],anchors]),a.output/('single-panel-'+str(i))) for i,x in enumerate(y)]
    for initialization in plan['final_initializations']:
        for mode in ['cohort','single']:
            predictions=[];valid=[]
            folders=[cohort] if mode=='cohort' else singles
            for i,prepared in enumerate(folders):
                values,stop,native=fit_prepared(prepared,author,a.output/(mode+'-init'+str(initialization)+'-fit'+str(i)),
                    seed+initialization,parameters,plan['final_max_iter'],plan['final_tolerance'],a.rscript)
                predictions.extend(values['full-rna'][:25 if mode=='cohort' else 1]);valid.extend([stop]*(25 if mode=='cohort' else 1))
                fits.append({'mode':mode,'initialization':initialization,'batch_index':i,'native':native})
            if len(predictions)!=25:raise ValueError('Every original query must be fitted once per setting')
            for original,q,stop in zip(generation,predictions,valid):
                truth=np.asarray(original['truth'],float)
                rows.append({**{k:original[k] for k in ['scenario','strength','noise_seed','counts_sha256','truth','actual_type_counts']},
                    'donor':a.donor,'method':'DSSC-controlled-'+mode+'-init'+str(initialization),
                    'prediction':q.tolist(),'MSE':float(np.mean((q-truth)**2)),
                    'stationarity_qualified':bool(stop),'native_budget_output_valid':True})
            write(a.output/'query-results.json',rows)
    write(a.output/'fits.json',fits)
    write(a.output/'source-only-selection.json',{'parameters':parameters,'cv_score':score,'search':search,'anchor_detail':detail})
    seal(a.output,record)


if __name__=='__main__':main()
