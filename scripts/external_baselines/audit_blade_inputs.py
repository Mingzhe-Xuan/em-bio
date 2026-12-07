"""Slurm-only source mass audit; no model fitting or evaluation labels."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','input-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Real source mass audit requires Slurm and exact source')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.advanced import reference_moments
    from emfm.evaluation.external_baselines.readouts import source_retained_rna
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    index,parent=validated_bundle(a.input,a.input_status,a.input_source,a.input_manifest_sha256)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=2**20,scratch_bytes=64*2**20)
    rows=[]
    for item in index:
        folder=a.input/item['directory'];source=sparse.load_npz(folder/'source-counts.npz')
        with np.load(folder/'input.npz',allow_pickle=False) as z:types=z['source_types'];k=z['pooled_profile'].shape[1]
        mean,var,n=reference_moments(source,types,k,log_cpm=True);visible=np.all(var>0,axis=1)
        mass=source_retained_rna(source,types,k,visible)
        rows.append({'dataset':item['dataset'],'fold':item['fold'],'components':item['components'],
                     'genes':source.shape[1],'retained_genes':int(visible.sum()),'source_mean_CPM_retained_fraction':mass.tolist(),
                     'source_unit':item['source_unit'],'target':item['target']})
        (output/'progress.json').write_text(json.dumps({'folds_audited':len(rows)}))
    (output/'source-mass-audit.json').write_text(json.dumps(rows,indent=2))
    (output/'completed.json').write_text(json.dumps({'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,
        'input_manifest_sha256':a.input_manifest_sha256,'source_statistics_only':True,'no_evaluation_labels_read':True,'storage':storage,
        'artifacts':{'source-mass-audit.json':{'size':(output/'source-mass-audit.json').stat().st_size,'sha256':sha256_file(output/'source-mass-audit.json')}}},indent=2))


if __name__=='__main__':main()
