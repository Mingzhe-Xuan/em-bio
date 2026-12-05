"""Slurm-only original316 prefix verification and optional full publisher adoption."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/geneformer-original316-recovery-v1.json'))
    p.add_argument('--expected-prefix-size',type=int,required=True);p.add_argument('--expected-prefix-sha256',required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--adopt',action='store_true');args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real complete prefix/model hashing requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.data.resource_budget import original316_recovery_budget
    plan=json.loads(args.plan.read_text());manifest=json.loads(Path(plan['asset_manifest']).read_text())
    assets=manifest['assets'];weights=[a for a in assets if a['filename']=='model.safetensors']
    if (len(weights)!=1 or len({a['filename'] for a in assets})!=len(assets)
            or manifest['variant']!='Geneformer-V2-316M'):
        raise ValueError('Exact unique original316 native publisher assets required')
    asset=weights[0];directory=Path(plan['model_directory']);incoming=Path(plan['incoming_file']);formal=directory/asset['filename']
    if (directory.is_absolute() or '..' in directory.parts or len(directory.parts)<2 or directory.parts[0]!='models'
            or incoming.parent!=directory or incoming.name!=asset['filename']+'.sftp-window-partial'):
        raise ValueError('Exact task model directory and declared single incoming basename required')
    root=Path.cwd().resolve();owner=root.stat().st_uid
    for relative in (directory,incoming,formal):
        path=root
        for part in relative.parts:
            path=path/part
            if path.is_symlink():raise ValueError('Symlink resource paths refused')
        if not path.resolve().is_relative_to(root/'models'):raise ValueError('Resource must remain in task models directory')
    if not directory.is_dir() or directory.stat().st_uid!=owner:raise ValueError('Owned task model directory required')
    metadata={}
    for item in assets:
        if item is asset:continue
        name=item['filename'];path=directory/name
        if (Path(name).name!=name or path.is_symlink() or not path.is_file() or path.stat().st_uid!=owner
                or path.stat().st_size!=item['size'] or sha256_file(path)!=item['sha256']):
            raise ValueError('Every pinned publisher metadata asset must be installed and SHA verified')
        metadata[name]=item['sha256']
    already_formal=formal.exists() and not incoming.exists()
    source=formal if already_formal else incoming
    if (not source.is_file() or source.stat().st_uid!=owner or source.stat().st_size!=args.expected_prefix_size
            or not 0<=args.expected_prefix_size<=asset['size']
            or (formal.exists() and not already_formal)):
        raise ValueError('Exact expected regular incoming prefix or sole already formal model required')
    full=args.expected_prefix_size==asset['size']
    if ((args.adopt or already_formal) and not full) or (full and args.expected_prefix_sha256!=asset['sha256']):
        raise ValueError('Adoption requires complete exact publisher size and SHA')
    identity=lambda path:(path.stat().st_dev,path.stat().st_ino,path.stat().st_size,path.stat().st_mtime_ns)
    before=identity(source);actual=sha256_file(source)
    if actual!=args.expected_prefix_sha256:raise ValueError('Entire incoming prefix SHA differs from exact local publisher prefix')
    budget=original316_recovery_budget(plan,asset,shutil.disk_usage('.').free,verified_existing_bytes=args.expected_prefix_size)
    output=Path('runs/resource-adoption' if args.adopt else 'runs/resource-prefixes')/args.run_id
    output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'plan':plan,'plan_sha256':sha256_file(args.plan),'asset_manifest_sha256':sha256_file(plan['asset_manifest']),
            'publisher_manifest':manifest,'expected_prefix_size':args.expected_prefix_size,
            'expected_prefix_sha256':args.expected_prefix_sha256,'adopt':args.adopt,'already_formal':already_formal}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    prefix={'size':args.expected_prefix_size,'sha256':actual,'full_local_prefix_sha256_verified':True,
            'full_publisher_sha256_verified':full,'installed_metadata_sha256':metadata,'budget':budget}
    with (output/'verified-prefix.json').open('x') as f:json.dump(prefix,f,indent=2);f.flush();os.fsync(f.fileno())
    if identity(source)!=before or source.is_symlink():raise ValueError('Incoming publisher resource changed during verification')
    if args.adopt and not already_formal:
        os.link(incoming,formal);incoming.unlink()
    done={**config,'config_sha256':sha256_file(output/'config.json'),'prefix':prefix,
          'full_model_adopted':bool(args.adopt or already_formal),
          'model':{'filename':asset['filename'],'size':asset['size'],'sha256':asset['sha256'],
                   'full_publisher_sha256_verified':bool(full and (args.adopt or already_formal))},
          'artifacts':{'verified-prefix.json':{'size':(output/'verified-prefix.json').stat().st_size,
                                             'sha256':sha256_file(output/'verified-prefix.json')}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
