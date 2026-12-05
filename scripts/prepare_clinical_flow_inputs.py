"""Slurm-only immutable count/cache preparation for original clinical flow observables."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/clinical-flow-inputs-v1.json'))
    p.add_argument('--directory',type=Path,default=Path('data/clinical-blood'));p.add_argument('--rscript',type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--storage-root',type=Path);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real count conversion and reference preparation require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    if args.directory.is_absolute() or '..' in args.directory.parts or args.directory.parts[:1]!=('data',):p.error('Task data directory required')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record
    from emfm.data.clinical_flow_inputs import read_count_export,assemble_clinical_inputs
    plan=json.loads(args.plan.read_text());protocol_path=Path(plan['protocol']);protocol=json.loads(protocol_path.read_text())
    gate,done=successful_record(plan['target_gate_directory'])
    if (sha256_file(protocol_path)!=plan['protocol_sha256'] or gate['protocol_sha256']!=plan['protocol_sha256']
            or done['config_sha256']!=plan['target_gate_config_sha256'] or not done['target_link_verified']
            or not done['donor_roles_frozen'] or done['model_fit_performed']):
        raise ValueError('Exact independently successful original-flow identity and donor-role gate required')
    manifest=Path(protocol['source_manifest']);original=Path(protocol['original_metadata_manifest'])
    if sha256_file(manifest)!=protocol['source_manifest_sha256']:raise ValueError('Exact immutable clinical source manifest required')
    assets={a['filename']:a for a in json.loads(manifest.read_text())['assets']}
    metadata_asset=json.loads(original.read_text())['asset'];assets[metadata_asset['filename']]=metadata_asset;verified={}
    for name in protocol['resources']:
        a=assets[name];path=args.directory/name
        if (Path(name).name!=name or path.is_symlink() or path.stat().st_size!=a['size'] or sha256_file(path)!=a['sha256']
                or gate['verified_source_sha256'][name]!=a['sha256']):
            raise ValueError('All original count/reference/flow/metadata bytes must retain their complete source SHA')
        verified[name]=a['sha256']
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    filesystem=validated_persistent_root(Path.cwd(),args.storage_root) if args.storage_root else Path('.')
    if (plan['reserve_bytes']<4823859200 or plan['maximum_output_bytes']!=64*1024**2 or plan['scratch_bytes']<64*1024**2
            or shutil.disk_usage(filesystem).free<plan['reserve_bytes']+2*plan['maximum_output_bytes']+plan['scratch_bytes']):
        raise ValueError('Exact bounded clinical-input output allowance above existing absolute reserve required')
    storage=None
    if args.storage_root:
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'clinical-flow-inputs',args.run_id,
            estimated_output_bytes=plan['maximum_output_bytes'],scratch_bytes=plan['scratch_bytes'])
    else:
        output=Path('runs/clinical-flow-inputs')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    caller=Path(__file__).with_name('export_clinical_inputs.R');environment=dict(os.environ);environment['LC_ALL']='C'
    with tempfile.TemporaryDirectory(prefix='source-counts-',dir=output) as temporary:
        result=subprocess.run([str(args.rscript),'--vanilla',str(caller),str(args.directory.resolve()),str(Path(temporary).resolve())],
                              capture_output=True,text=True,encoding='utf-8',check=True,timeout=180,env=environment)
        folder=Path(temporary);rna=read_count_export(folder/'morandini_counts.rds.tsv');reference=read_count_export(folder/'linsley_purified_counts.rds.tsv')
        with (folder/'reference-labels.tsv').open(encoding='utf-8',newline='') as f:labels=list(csv.DictReader(f,delimiter='\t'))
        with (args.directory/metadata_asset['filename']).open(encoding='utf-8',newline='') as f:metadata=list(csv.DictReader(f,delimiter='\t'))
        x,r,axes,signature,roles=assemble_clinical_inputs(rna,reference,labels,metadata,protocol,signature_floor=plan['signature_floor'])
        original_roles=json.loads((Path(plan['target_gate_directory'])/'donor-roles.json').read_text())
        if roles!=original_roles:raise ValueError('Exact previously frozen original subject/label-budget roles required')
        sparse.save_npz(output/'rna-counts.npz',x);sparse.save_npz(output/'reference-counts.npz',r)
        np.savez_compressed(output/'axes.npz',**axes);np.savez_compressed(output/'reference-model.npz',**signature)
        np.testing.assert_array_equal(sparse.load_npz(output/'rna-counts.npz').toarray(),x.toarray())
        np.testing.assert_array_equal(sparse.load_npz(output/'reference-counts.npz').toarray(),r.toarray())
    (output/'donor-roles.json').write_text(json.dumps(roles,indent=2));(output/'r-stderr.txt').write_text(result.stderr)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'plan':plan,'plan_sha256':sha256_file(args.plan),
            'protocol_sha256':sha256_file(protocol_path),'target_gate_config_sha256':done['config_sha256'],
            'verified_source_sha256':verified,'r_export_source_sha256':sha256_file(caller),'rscript':str(args.rscript),
            'persistent_storage':storage,
            'scope':'Original native RNA/reference counts and raw measured flow observables; fixed reference signature is a working measurement feature, not certified clinical leaf fractions.'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    artifacts={f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.iterdir() if f.is_file() and f.name!='config.json'}
    if sum(a['size'] for a in artifacts.values())>plan['maximum_output_bytes']:raise ValueError('Clinical input cache exceeded exact payload allowance')
    complete={**config,'config_sha256':sha256_file(output/'config.json'),'paired_subjects':x.shape[0],'reference_libraries':r.shape[0],
              'common_genes':len(signature['common_gene_ids']),'observed_readouts':axes['observed_flow'].shape[1],
              'count_cache_replay_verified':True,'source_counts_are_UMI_certified':False,'model_prediction_fit_performed':False,'artifacts':artifacts}
    (output/'completed.json').write_text(json.dumps(complete,indent=2));print(json.dumps(complete),flush=True)


if __name__=='__main__':main()
