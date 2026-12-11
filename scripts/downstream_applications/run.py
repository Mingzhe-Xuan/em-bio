"""Reference-only GPGA and matched controls on independently phenotyped bulk."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['blood','pancreas'],required=True)
    p.add_argument('--reference-scope',choices=['core','full'],required=True)
    p.add_argument('--audit-directory',type=Path,required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/downstream-applications-v1.json'))
    p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--rscript',type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real application fitting requires immutable Slurm execution')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record
    from emfm.evaluation.downstream_applications.design import literal_join
    from emfm.evaluation.downstream_applications.fitting import source_pools, reference_panel, prepare_geometry, fit_query
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.models.author_emixed import author_emixed_rna
    started=perf_counter();plan=json.loads(a.plan.read_text())
    audit=json.loads((a.audit_directory/'completed.json').read_text())
    assert audit['complete'] and audit['plan_sha256']==sha256_file(a.plan) and not audit['model_fit_performed']
    for name,item in audit['artifacts'].items():
        path=a.audit_directory/name
        assert path.stat().st_size==item['size'] and sha256_file(path)==item['sha256'],name
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=512*2**20)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
    gpga=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text())
    assert gpga['program_groups']==plan['programs']==4
    config={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'case':a.case,
        'reference_scope':a.reference_scope,
        'plan':plan,'plan_sha256':sha256_file(a.plan),'audit_sha256':sha256_file(a.audit_directory/'completed.json'),
        'GPGA_original_settings_sha256':sha256_file('configs/deconvolution-count-supported-programs-v1.json'),'storage':storage}
    write('config.json',config)
    if a.case=='blood':
        if a.reference_scope!='full':raise ValueError('Retain all six original blood reference classes')
        parent=Path(plan['blood']['input_directory']);_,done=successful_record(parent)
        assert done['config_sha256']==plan['blood']['input_config_sha256']
        with np.load(parent/'axes.npz',allow_pickle=False) as z:axes={k:z[k] for k in z.files}
        x=sparse.load_npz(parent/'rna-counts.npz');r=sparse.load_npz(parent/'reference-counts.npz')
        genes=axes['gene_ids'];refgenes=axes['reference_gene_ids'];ids=axes['sample_ids']
        components=axes['component_names'];labels=components[axes['reference_components']]
        refids=axes['reference_sample_ids'];sources=None
        with Path(plan['blood']['metadata_path']).open(newline='',encoding='utf-8') as f:metadata=list(csv.DictReader(f,delimiter='\t'))
        metadata=literal_join(ids,metadata,sample_key='GSM_rna',subject_key='Subject')
        np.savez_compressed(out/'independent-flow.npz',sample_ids=ids,observed_flow=axes['observed_flow'],target_names=axes['target_names'])
    else:
        parent=a.audit_directory
        x=sparse.load_npz(parent/'bulk-counts.npz');r=sparse.load_npz(parent/'reference-counts.npz')
        with np.load(parent/'bulk-axes.npz',allow_pickle=False) as z:genes=z['gene_ids'];ids=z['sample_ids']
        with np.load(parent/'reference-axes.npz',allow_pickle=False) as z:refgenes=z['gene_ids'];refids=z['sample_ids']
        meta=pd.read_csv(parent/'reference-metadata.tsv',sep='\t',dtype=str,keep_default_na=False)
        assert meta['sample_id'].tolist()==refids.tolist()
        labels=meta['cellType'].to_numpy();sources=meta['SubjectName'].to_numpy()
        if a.reference_scope=='core':
            primary_types=['acinar','alpha','beta','delta','ductal','gamma']
            assert set(primary_types)<=set(labels)
            keep=np.isin(labels,primary_types)
            r=r[keep];refids=refids[keep];labels=labels[keep];sources=sources[keep]
        metadata=pd.read_csv(parent/'bulk-metadata.tsv',sep='\t',dtype=str,keep_default_na=False).to_dict('records')
        assert [row['sample_id'] for row in metadata]==ids.tolist()
        metadata=literal_join(ids,metadata,sample_key='sample_id',subject_key='SubjectName')
    common=sorted(set(genes)&set(refgenes));assert len(common)>=max(plan['gene_panels'])
    xi={g:i for i,g in enumerate(genes)};ri={g:i for i,g in enumerate(refgenes)}
    x=x[:,[xi[g] for g in common]];r=r[:,[ri[g] for g in common]].toarray()
    blocks,types,source_audit=source_pools(r,refids,labels,sources)
    write('reference-sources.json',{'types':types,'sources':source_audit,'common_genes':len(common),
        'selection':'Six prespecified major pancreatic types' if a.case=='pancreas' and a.reference_scope=='core' else 'All observed annotated reference types',
        'clinical_outcomes_used':False})
    write('metadata.json',metadata)
    summary=[]
    for size in plan['gene_panels']:
        index,scores=reference_panel(blocks,common,size)
        selected=[b[index] for b in blocks];counts=x[:,index].toarray()
        reference,pooled,parts,partition_audit,partition_fit=prepare_geometry(selected,gpga,a.case+'|'+str(size))
        write('panel-'+str(size)+'-partition.json',partition_audit)
        arrays={'reference':reference,'pooled':pooled,'gene_ids':np.asarray(common)[index],'reference_selection_score':scores,
                **{'partition_'+k:v for k,v in parts.items()}}
        np.savez_compressed(out/('panel-'+str(size)+'-geometry.npz'),**arrays)
        methods=['GPGA','count-multi','count-pooled','NNLS-multi'];predictions={m:np.full((len(ids),len(types)),np.nan) for m in methods}
        qualified={m:np.zeros(len(ids),dtype=bool) for m in methods}
        with gzip.open(out/('panel-'+str(size)+'-traces.jsonl.gz'),'xt',encoding='utf-8') as traces:
            for i,y in enumerate(counts):
                answers=fit_query(y,reference,pooled,parts,gpga)
                for method,fit in answers.items():
                    if 'weights' in fit:predictions[method][i]=fit['weights']
                    qualified[method][i]=fit['converged']
                    # Keep optimizer and identification evidence without redundant start vectors.
                    record={k:v for k,v in fit.items() if k not in ['starts','objective_history_per_read','probability']}
                    traces.write(json.dumps({'sample_id':str(ids[i]),'method':method,'fit':record},allow_nan=False,
                        default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
                if (i+1)%20==0:print('QUERY_FITS',a.case,size,i+1,len(ids),flush=True)
        # Native author RNA core, same selected genes and pooled type signatures.
        try:
            native=author_emixed_rna(counts,pooled,Path('cache/foundation-source-archives'),a.rscript,scratch_directory=out)
            predictions['EMixed-RNA']=native['native_read_fractions'];qualified['EMixed-RNA']=np.ones(len(ids),dtype=bool)
            write('panel-'+str(size)+'-emixed-source.json',{k:v for k,v in native.items() if k not in ['native_read_fractions','paper_cell_size_corrected_fractions']})
        except (ValueError,RuntimeError,FileNotFoundError) as exc:
            write('panel-'+str(size)+'-emixed-failure.json',{'error':type(exc).__name__+': '+str(exc)})
        np.savez_compressed(out/('panel-'+str(size)+'-predictions.npz'),sample_ids=ids,type_names=np.asarray(types),
            **predictions,**{m+'__qualified':v for m,v in qualified.items()})
        summary.append({'panel':size,'subjects':len(ids),'type_count':len(types),
            'qualified':{m:int(v.sum()) for m,v in qualified.items()},'source_program_converged':bool(partition_fit['converged'])})
        write('fit-summary.json',summary);print('PANEL_COMPLETE',a.case,size,summary[-1],flush=True)
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}
    write('completed.json',{**config,'complete':True,'artifacts':artifacts,'seconds':perf_counter()-started,
        'phenotypes_used_for_model_fitting':False,'panels':summary})
    print('COMPLETE',str(out),flush=True)


if __name__=='__main__':main()
