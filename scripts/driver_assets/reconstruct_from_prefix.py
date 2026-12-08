"""Slurm-only exact driver blob reconstruction from a verified existing prefix."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/native-driver-prefix-reconstruction-v1.json'))
    for name in ['prefix','asset-root','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual native driver resource reconstruction requires Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.driver_assets.prefix import reconstruct
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    spec=json.loads(plan.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    for path in [a.prefix,a.asset_root]:
        if path.is_symlink() or not path.resolve().is_relative_to(root/'cache'):
            raise ValueError('Owned persistent resource cache paths required')
    if not a.asset_root.is_dir():raise ValueError('Existing selected-asset cache required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'native-driver-prefix-reconstruction',a.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=256*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    audit=reconstruct(a.prefix,spec,output)
    blob=output/spec['gzip']['name'];final=a.asset_root/spec['gzip']['name']
    if final.exists():
        if final.is_symlink() or sha256_file(final)!=spec['gzip']['sha256']:
            raise ValueError('Refuse overwriting a previous different asset')
    else:
        # Same-filesystem link publishes a verified blob without an overwrite race.
        os.link(blob,final)
    if final.stat().st_size!=spec['gzip']['size'] or sha256_file(final)!=spec['gzip']['sha256']:
        raise ValueError('Final cache must match the complete original compressed asset')
    (output/'reconstruction.json').write_text(json.dumps(audit,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'asset_root':str(a.asset_root),
        'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'asset_gzip':str(final),'audit':audit}),flush=True)


if __name__=='__main__':main()
