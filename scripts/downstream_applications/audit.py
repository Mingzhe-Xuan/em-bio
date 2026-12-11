"""Slurm-only biological application input and phenotype identity audit."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--rscript',type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real data processing requires Slurm and an immutable source snapshot')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record
    from emfm.evaluation.downstream_applications.design import literal_join, numeric_audit
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    plan=json.loads(a.plan.read_text())
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=1024*2**20)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n')
    config={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'plan':plan,'plan_sha256':sha256_file(a.plan),'storage':storage,'model_fit_performed':False}
    write('config.json',config)
    bp=plan['blood'];parent=Path(bp['input_directory'])
    src,done=successful_record(parent)
    if done['config_sha256']!=bp['input_config_sha256']:
        raise ValueError('Exact original clinical input producer required')
    metadata=Path(bp['metadata_path'])
    assert sha256_file(metadata)==bp['metadata_sha256']
    with metadata.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    with np.load(parent/'axes.npz',allow_pickle=False) as z:axes={k:z[k] for k in z.files}
    ordered=literal_join(axes['sample_ids'],rows,sample_key='GSM_rna',subject_key='Subject')
    assert len(ordered)==bp['expected_subjects']
    field_names=list(rows[0]);numeric_fields=[n for n in field_names if n.lower() in ['age','bmi'] or n in bp['primary_endpoints']]
    blood={'subjects':len(ordered),'metadata_fields':field_names,'numeric':numeric_audit(ordered,numeric_fields),
           'reference_types':axes['component_names'].tolist(),'flow_targets':axes['target_names'].tolist(),
           'verified_input_config_sha256':done['config_sha256'],'original_metadata_sha256':sha256_file(metadata)}
    write('blood-audit.json',blood)
    print('BLOOD_AUDIT',json.dumps(blood),flush=True)
    pp=plan['pancreas'];data=Path(pp['data_directory']);audit={};source_hashes={}
    for spec in pp['resources']:
        name=spec['name'];download=data/(name+'.download');dest=data/name
        acquisition=json.loads((data/(name+'.acquisition.json')).read_text())
        assert acquisition['exit_code']==0 and acquisition['url']==spec['url']
        path=download if download.exists() else dest
        assert path.stat().st_size==acquisition['bytes'] and path.stat().st_size>1000
        digest=sha256_file(path);source_hashes[name]={'size':path.stat().st_size,'sha256':digest,'url':spec['url']}
        if dest.exists():assert sha256_file(dest)==digest
        else:path.rename(dest)
        role=spec['role']
        r=subprocess.run([str(a.rscript),'--vanilla',str(Path(__file__).with_name('export_eset.R')),str(dest),role,str(out)],
            capture_output=True,text=True,timeout=300,check=False)
        (out/(role+'-R-output.txt')).write_text(r.stdout+'\n'+r.stderr)
        if r.returncode:raise RuntimeError('Original RDS export failed: '+role+'; full R output retained')
        frame=pd.read_csv(out/(role+'-counts.tsv.gz'),sep='\t',index_col=0)
        meta=pd.read_csv(out/(role+'-metadata.tsv'),sep='\t',dtype=str,keep_default_na=False)
        x=frame.to_numpy(dtype=float).T
        assert frame.index.is_unique and frame.columns.is_unique and meta['sample_id'].tolist()==frame.columns.tolist()
        assert np.isfinite(x).all() and np.all(x>=0) and np.all(x.sum(axis=1)>0)
        sparse.save_npz(out/(role+'-counts.npz'),sparse.csr_matrix(x))
        np.savez_compressed(out/(role+'-axes.npz'),gene_ids=np.asarray(frame.index,dtype=str),sample_ids=np.asarray(frame.columns,dtype=str))
        counts={col:meta[col].value_counts(dropna=False).to_dict() for col in meta.columns
                if col.lower() in ['celltype','celltypeid','subjectname','sampleid','gender','tissue']}
        audit[role]={'shape_samples_genes':list(x.shape),'metadata_columns':meta.columns.tolist(),
            'fractional_entries':int(np.sum(x!=np.rint(x))),'numeric':numeric_audit(meta.to_dict('records'),
                [n for n in meta.columns if n.lower() in ['age','bmi','hba1c']]),'metadata_counts':counts,
            'source':source_hashes[name]}
        write('pancreas-audit.json',audit);print('PANCREAS_AUDIT',role,json.dumps(audit[role]),flush=True)
    write('resource-identities.json',source_hashes)
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}
    write('completed.json',{**config,'complete':True,'artifacts':artifacts,'blood_subjects':len(ordered),
                           'pancreas_roles':list(audit),'model_fit_performed':False})
    print('COMPLETE',str(out),flush=True)


if __name__=='__main__':main()
