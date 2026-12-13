"""Slurm-only DSSC on the existing real clinical and measured-state cohorts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['clinical','state'],required=True)
    for name in ['parent','output','source-cache','rscript']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-sha256',required=True)
    p.add_argument('--input',type=Path)
    p.add_argument('--donor')
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--search-mode',choices=['full','certified-pcc'],default='full')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real cohort fitting and analyses require immutable Slurm execution')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.external_baselines.io import validated_method_run,validated_bundle
    from emfm.evaluation.dssc_baseline.adapter import verified_author
    from emfm.evaluation.dssc_major.core import prepare_arrays
    from emfm.evaluation.dssc_major.workflow import cohort_fits,extend_predictions,original_state_rows
    from emfm.evaluation.downstream_applications.blend import native_reference
    from emfm.data.geneformer_embeddings import successful_record
    from run import digest,write,seal
    root=Path(__file__).resolve().parents[2]
    plan_path=root/'configs/dssc-major-v1.json';plan=json.loads(plan_path.read_text())
    base=json.loads((root/plan['base_protocol']).read_text())
    done=json.loads((a.parent/'completed.json').read_text())
    receipt=Path('logs/job-'+done['job_id']+'-status.json')
    validated_method_run(a.parent,receipt,done['source_commit'],a.parent_sha256)
    author=verified_author(a.source_cache,json.loads((root/base['author_manifest']).read_text()))
    if a.workers>int(os.environ.get('SLURM_CPUS_PER_TASK','1')):raise ValueError('Workers exceed Slurm allocation')
    a.output.mkdir(parents=True,exist_ok=False)
    record={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'kind':a.kind,'plan_sha256':digest(plan_path),'parent_manifest_sha256':a.parent_sha256,
            'parent_job':done['job_id'],'parent_source':done['source_commit'],'paper_updated':False,
            'search_mode':a.search_mode,
            'native_budget_outputs_and_stationarity_separated':True,
            'query_policy':'Actual permitted unlabelled cohort jointly fitted; no synthetic anchors and no phenotype inputs'}
    write(a.output/'config.json',record)
    summaries=[]
    if a.kind=='clinical':
        if done['phenotypes_used_for_model_fitting']:raise ValueError('Frozen phenotype-blind application fit required')
        sources=json.loads((a.parent/'reference-sources.json').read_text());types=sources['types']
        widths=[len(r['source_labels']) for r in sources['sources']]
        if [r['type'] for r in sources['sources']]!=types:raise ValueError('Frozen source/type axes required')
        if done['case']=='blood':
            cache=Path(done['plan']['blood']['input_directory']);_,cached=successful_record(cache)
            if cached['config_sha256']!=done['plan']['blood']['input_config_sha256']:raise ValueError('Frozen blood cache required')
            with np.load(cache/'axes.npz',allow_pickle=False) as z:genes,ids=z['gene_ids'],z['sample_ids']
            counts=sparse.load_npz(cache/'rna-counts.npz')
        else:
            cache=Path('/data/users/xmz/em-bio/runs/downstream-applications/discovery-v1')
            if digest(cache/'completed.json')!=done['audit_sha256']:raise ValueError('Frozen pancreas audit required')
            audit=json.loads((cache/'completed.json').read_text())
            validated_method_run(cache,Path('logs/job-'+audit['job_id']+'-status.json'),audit['source_commit'],done['audit_sha256'])
            with np.load(cache/'bulk-axes.npz',allow_pickle=False) as z:genes,ids=z['gene_ids'],z['sample_ids']
            counts=sparse.load_npz(cache/'bulk-counts.npz')
        lookup={g:i for i,g in enumerate(genes)}
        if len(lookup)!=len(genes):raise ValueError('Unique original genes required')
        for panel in done['plan']['gene_panels']:
            stem='panel-'+str(panel)
            with np.load(a.parent/(stem+'-geometry.npz'),allow_pickle=False) as z:geom={k:z[k] for k in z.files}
            with np.load(a.parent/(stem+'-predictions.npz'),allow_pickle=False) as z:original={k:z[k] for k in z.files}
            if not np.array_equal(ids,original['sample_ids']) or types!=original['type_names'].tolist():
                raise ValueError('Every original query and type must retain its order')
            y=counts[:,[lookup[g] for g in geom['gene_ids']]].toarray()
            source,labels,groups=native_reference(geom['reference'],widths)
            out=a.output/stem;out.mkdir()
            meta=prepare_arrays(y,source,labels,len(types),base['preprocessing'],author,out/'prepared',done['plan']['seed'],a.rscript)
            fits,search=cohort_fits(out/'prepared',author,out/'native',done['plan']['seed'],plan,a.rscript,workers=a.workers,search_mode=a.search_mode)
            additions={};details={}
            for selector,r in fits.items():
                name='DSSC-'+selector;valid=np.ones(len(y),bool)
                additions[name]=(r['prediction'],valid)
                additions[name+'-strict']=(r['prediction'],np.full(len(y),r['stationarity_qualified'],bool))
                details[selector]={k:v for k,v in r.items() if k!='prediction'}
            extended=extend_predictions(original,additions)
            for key in original:np.testing.assert_array_equal(extended[key],original[key])
            np.savez_compressed(a.output/(stem+'-predictions.npz'),**extended)
            shutil.copy2(a.parent/(stem+'-geometry.npz'),a.output/(stem+'-geometry.npz'))
            summaries.append({'panel':panel,'subjects':len(ids),'types':types,'preprocessing':meta,
                              'search':search,'settings':details,'original_arrays_bitwise_preserved':True})
            write(a.output/'fit-summary.json',summaries)
            print('COHORT_DSSC_PANEL',done['case'],done['reference_scope'],panel,flush=True)
        for name in ['metadata.json','reference-sources.json','independent-flow.npz']:
            if (a.parent/name).exists():shutil.copy2(a.parent/name,a.output/name)
        record.update(case=done['case'],reference_scope=done['reference_scope'],plan=done['plan'],
                      phenotypes_used_for_model_fitting=False)
    else:
        state_plan=root/'configs/deconvolution-state-mixture-v1.json'
        if done['protocol_sha256']!=digest(state_plan) or done['donor']!=a.donor:
            raise ValueError('Exact original measured-state producer required')
        state=json.loads(state_plan.read_text());spec=base['input']
        index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
        items=[r for r in index if r['dataset']=='kang' and r['original_case_audit']['donor']==a.donor
               and r['original_case_audit']['condition']=='ctrl']
        if len(items)!=1:raise ValueError('One exact original held-out control fold required')
        item=items[0];audit=json.loads((a.parent/'input-audit.json').read_text())
        if (audit['gene_positions_sha256']!=item['original_case_audit']['gene_positions_sha256']
                or audit['training_donors']!=item['original_case_audit']['source_donors'] or audit['types']!=item['components']
                or not audit['whole_query_donor_excluded'] or not audit['response_half_not_used_for_generation']):
            raise ValueError('Identical genes, types, whole-donor source exclusion and disjoint response half required')
        folder=a.input/item['directory']
        with np.load(folder/'input.npz',allow_pickle=False) as z:labels,groups=z['source_types'],z['source_groups']
        source=sparse.load_npz(folder/'source-counts.npz')
        generation=json.loads((a.parent/'generation.json').read_text())
        with np.load(a.parent/'query-counts.npz',allow_pickle=False) as z:
            y=z['counts'].copy();original_state_rows(generation,y,z['generator_qualified'])
        if y.shape[1]!=item['genes']:raise ValueError('Exact original gene axis required')
        seed=int.from_bytes(hashlib.sha256((str(base['seed'])+'|state|'+a.donor).encode()).digest()[:4],'big')
        meta=prepare_arrays(y,source,labels,len(item['components']),base['preprocessing'],author,a.output/'prepared',seed,a.rscript)
        fits,search=cohort_fits(a.output/'prepared',author,a.output/'native',seed,plan,a.rscript,workers=a.workers,search_mode=a.search_mode)
        rows=[]
        for selector,r in fits.items():
            for original,q in zip(generation,r['prediction']):
                truth=np.asarray(original['truth'],float)
                rows.append({**{k:original[k] for k in ['scenario','strength','noise_seed','counts_sha256','truth','actual_type_counts']},
                    'donor':a.donor,'method':'DSSC-'+selector,'prediction':q.tolist(),
                    'MSE':float(np.mean((q-truth)**2)),'stationarity_qualified':r['stationarity_qualified'],
                    'native_budget_output_valid':True,'query_truth_used_for_inference':False})
        write(a.output/'query-results.json',rows)
        write(a.output/'fit-summary.json',{'preprocessing':meta,'search':search,
            'settings':{s:{k:v for k,v in r.items() if k!='prediction'} for s,r in fits.items()},
            'original_query_count_hashes_verified':25,'source_donors':audit['training_donors']})
        record.update(donor=a.donor,input_manifest_sha256=spec['manifest_sha256'],
                      original_state_protocol_sha256=digest(state_plan),original_queries_replayed=25)
    seal(a.output,record)


if __name__=='__main__':main()
