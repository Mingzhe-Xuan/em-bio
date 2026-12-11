"""Slurm-only native BLEND extension of frozen biological application predictions."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['fit-directory','source-cache','archive-cache','rscript','storage-root']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--parent-manifest-sha256',required=True)
    p.add_argument('--methods',nargs='+',choices=['blend-default-full-rna','blend-emmap-full-rna'])
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual author BLEND fitting requires Slurm and immutable source')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.downstream_applications.blend import METHODS,native_reference,extend_arrays
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    methods=METHODS if a.methods is None else tuple(a.methods)
    if len(set(methods))!=len(methods):raise ValueError('Each selected BLEND setting must appear once')
    began=perf_counter();parent=a.fit_directory;done=json.loads((parent/'completed.json').read_text())
    if sha256_file(parent/'completed.json')!=a.parent_manifest_sha256:
        raise ValueError('The exact frozen parent manifest SHA is required')
    if not done['complete'] or done['phenotypes_used_for_model_fitting']:
        raise ValueError('Complete original phenotype-blind application fit required')
    for name,item in done['artifacts'].items():
        q=parent/name
        if q.stat().st_size!=item['size'] or sha256_file(q)!=item['sha256']:
            raise ValueError('Every unchanged original parent artifact required: '+name)
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    def write(name,obj):(out/name).write_text(json.dumps(obj,indent=2,allow_nan=False,
        default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
    config={**{k:done[k] for k in ['case','reference_scope','plan','plan_sha256']},
        'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'parent_fit_sha256':sha256_file(parent/'completed.json'),'parent_fit_source':done['source_commit'],
        'parent_fit_job':done['job_id'],'storage':storage,'methods':methods,
        'reference_policy':'Exactly the frozen positive GPGA per-template profiles, dropping only numerical padding aliases; no reference or phenotype tuning',
        'query_policy':'Same complete unlabeled query batch for both author settings; default native filter may use that batch. No clinical labels supplied to author calls.',
        'readout':'Original selected-panel RNA using the existing native retained-mass reference-mixture readout'}
    write('config.json',config)
    sources=json.loads((parent/'reference-sources.json').read_text());types=sources['types']
    widths=[len(r['source_labels']) for r in sources['sources']]
    assert [r['type'] for r in sources['sources']]==types
    if done['case']=='blood':
        cache=Path(done['plan']['blood']['input_directory'])
        _,cached=successful_record(cache)
        if cached['config_sha256']!=done['plan']['blood']['input_config_sha256']:
            raise ValueError('Exact original blood count cache required')
        with np.load(cache/'axes.npz',allow_pickle=False) as z:genes=z['gene_ids'];ids=z['sample_ids']
        counts=sparse.load_npz(cache/'rna-counts.npz')
    else:
        cache=a.storage_root/'runs/downstream-applications/discovery-v1'
        if sha256_file(cache/'completed.json')!=done['audit_sha256']:
            raise ValueError('Exact original pancreas count audit required')
        for name,item in json.loads((cache/'completed.json').read_text())['artifacts'].items():
            q=cache/name
            if q.stat().st_size!=item['size'] or sha256_file(q)!=item['sha256']:
                raise ValueError('Original pancreas count-cache artifact changed: '+name)
        with np.load(cache/'bulk-axes.npz',allow_pickle=False) as z:genes=z['gene_ids'];ids=z['sample_ids']
        counts=sparse.load_npz(cache/'bulk-counts.npz')
    index={g:i for i,g in enumerate(genes)};assert len(index)==len(genes)
    for name in ['metadata.json','reference-sources.json','independent-flow.npz']:
        if (parent/name).exists():shutil.copy2(parent/name,out/name)
    providers={m:Provider(m,a.source_cache,a.archive_cache,a.rscript) for m in methods}
    summaries=[]
    for panel in done['plan']['gene_panels']:
        stem='panel-'+str(panel)
        with np.load(parent/(stem+'-geometry.npz'),allow_pickle=False) as z:geometry={k:z[k] for k in z.files}
        with np.load(parent/(stem+'-predictions.npz'),allow_pickle=False) as z:original={k:z[k] for k in z.files}
        if not np.array_equal(ids,original['sample_ids']) or types!=original['type_names'].tolist():
            raise ValueError('Exact original query/type ordering required')
        y=counts[:,[index[g] for g in geometry['gene_ids']]].toarray()
        reference,labels,groups=native_reference(geometry['reference'],widths)
        additions={};records={}
        for method,provider in providers.items():
            try:
                q,valid,detail,seconds=provider.infer(y.copy(),geometry['pooled'].copy(),reference.copy(),labels.copy(),
                    done['plan']['seed'],dict(dataset=done['case'],source_groups=groups.copy(),source_unit='Exact frozen GPGA normalized actual donor/template profiles; padding aliases removed'))
                additions[method]=(q,np.asarray(valid,bool));records[method]={'qualified':int(np.sum(valid)),
                    'seconds':seconds,'detail':detail,'status':'native_author_output'}
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                additions[method]=(np.full((len(y),len(types)),np.nan),np.zeros(len(y),bool))
                records[method]={'qualified':0,'status':'author_exception','error':type(exc).__name__+': '+str(exc)}
            write(stem+'-blend-native.json',records)
            print('NATIVE_BLEND',done['case'],done['reference_scope'],panel,method,records[method]['qualified'],flush=True)
        extended=extend_arrays(original,additions)
        for name in original:np.testing.assert_array_equal(extended[name],original[name])
        np.savez_compressed(out/(stem+'-predictions.npz'),**extended)
        shutil.copy2(parent/(stem+'-geometry.npz'),out/(stem+'-geometry.npz'))
        summaries.append({'panel':panel,'subjects':len(ids),'types':types,'actual_templates_by_type':widths,
            'original_arrays_bitwise_preserved':True,'qualified':{m:r['qualified'] for m,r in records.items()}})
        write('fit-summary.json',summaries)
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}
    write('completed.json',{**config,'complete':True,'phenotypes_used_for_model_fitting':False,
        'original_predictions_replayed':True,'artifacts':artifacts,'panels':summaries,'seconds':perf_counter()-began})


if __name__=='__main__':main()
