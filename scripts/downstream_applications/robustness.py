"""Refit readouts within donor bootstraps and compare paired biological effects."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blood-fit',type=Path,required=True)
    p.add_argument('--pancreas-fits',type=Path,nargs='+',required=True)
    p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real donor uncertainty analysis requires Slurm')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.downstream_applications.refit_uncertainty import refit_paired_bootstrap,paired_spearman_difference
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=8*2**20,scratch_bytes=64*2**20)
    def write(name,obj):(out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def load(folder):
        done=json.loads((folder/'completed.json').read_text());assert done['complete']
        for name,item in done['artifacts'].items():
            q=folder/name;assert q.stat().st_size==item['size'] and sha256_file(q)==item['sha256']
        with np.load(folder/'panel-1000-predictions.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        methods=[k for k in arrays if k not in ['sample_ids','type_names'] and not k.endswith('__qualified')]
        return done,arrays,methods,json.loads((folder/'metadata.json').read_text())
    done,z,methods,meta=load(a.blood_fit)
    assert done['case']=='blood' and len(meta)==156
    ids=z['sample_ids'].tolist();lookup={s:i for i,s in enumerate(ids)};folds=np.full(len(ids),-1)
    for j,role in enumerate(json.loads((Path(done['plan']['blood']['input_directory'])/'donor-roles.json').read_text())):
        for s in role['query']:assert folds[lookup[s]]==-1;folds[lookup[s]]=j
    assert np.all(folds>=0)
    with np.load(a.blood_fit/'independent-flow.npz',allow_pickle=False) as flow:
        assert flow['sample_ids'].tolist()==ids;y=flow['observed_flow']
    features={m:z[m] for m in methods if z[m+'__qualified'].all()}
    results=refit_paired_bootstrap(features,y,folds)
    write('blood-refit-bootstrap.json',{'n':156,'panel':1000,'comparisons':results,
        'ineligible_methods':[m for m in methods if m not in features],
        'parent_sha256':sha256_file(a.blood_fit/'completed.json')})
    for row in results:print('BLOOD_REFIT_BOOTSTRAP',json.dumps(row),flush=True)
    pancreas=[]
    for path in a.pancreas_fits:
        done,z,methods,meta=load(path);assert done['case']=='pancreas'
        keep=np.asarray([str(row['hba1c']).strip().lower() not in ['','na','nan','null'] for row in meta])
        outcome=np.asarray([float(row['hba1c']) for row,k in zip(meta,keep) if k]);assert len(outcome)==77
        beta=z['type_names'].tolist().index('beta')
        assert z['GPGA__qualified'][keep].all()
        for method in methods:
            if method=='GPGA' or not z[method+'__qualified'][keep].all():continue
            result={'reference_scope':done['reference_scope'],'control':method,
                **paired_spearman_difference(z['GPGA'][keep,beta],z[method][keep,beta],outcome),
                'parent_sha256':sha256_file(path/'completed.json')}
            pancreas.append(result);print('ISLET_PAIRED_CORRELATION',json.dumps(result),flush=True)
    write('islet-paired-correlations.json',pancreas)
    artifacts={q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}
    write('completed.json',{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'complete':True,'panel':1000,'subjects_resampled_as_whole_units':True,'readout_refitted_each_draw':True,
        'artifacts':artifacts,'storage':storage})


if __name__=='__main__':main()
