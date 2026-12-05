"""Slurm-only original-percent identity gate for prospective raw flow readout prediction."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path('configs/clinical-flow-observables-v1.json'))
    p.add_argument('--directory',type=Path,default=Path('data/clinical-blood'))
    p.add_argument('--rscript',type=Path,required=True);p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real source linkage and numerical audit require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    if args.directory.is_absolute() or '..' in args.directory.parts or args.directory.parts[:1]!=('data',):p.error('Task data directory required')
    from emfm.data.download import sha256_file
    from emfm.data.clinical_flow import audit_original_flow_link,prospective_donor_roles
    plan=json.loads(args.protocol.read_text());manifest=Path(plan['source_manifest'])
    if sha256_file(manifest)!=plan['source_manifest_sha256']:raise ValueError('Exact previously audited immutable resource manifest required')
    assets={x['filename']:x for x in json.loads(manifest.read_text())['assets']}
    original=Path(plan['original_metadata_manifest']);metadata_asset=json.loads(original.read_text())['asset'];assets[metadata_asset['filename']]=metadata_asset
    verified={}
    for name in plan['resources']:
        asset=assets[name];path=args.directory/name
        if (Path(name).name!=name or path.is_symlink() or not path.is_file()
                or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']):
            raise ValueError('Complete pinned existing resource size/SHA required before target comparison')
        verified[name]=asset['sha256']
    budget=plan['audit_output_reservation']
    if (budget['reserve_bytes']<4823859200 or budget['maximum_output_bytes']!=1048576 or budget['scratch_bytes']<67108864
            or shutil.disk_usage('.').free<budget['reserve_bytes']+2*budget['maximum_output_bytes']+budget['scratch_bytes']):
        raise ValueError('Unchanged absolute output floor and explicit small audit reservation required')
    caller=Path(__file__).with_name('export_clinical_flow.R');environment=dict(os.environ);environment['LC_ALL']='C'
    result=subprocess.run([str(args.rscript),'--vanilla',str(caller),str(args.directory/'morandini_facs.rds')],
                          capture_output=True,text=True,encoding='utf-8',check=True,timeout=60,env=environment)
    reader=csv.DictReader(io.StringIO(result.stdout),delimiter='\t');names=reader.fieldnames
    if names is None or names[:1]!=['sample_id'] or len(set(names))!=len(names):raise ValueError('Exact unique exported flow header required')
    rows=list(reader);ids=[r['sample_id'] for r in rows];values=[[float(r[t]) for t in names[1:]] for r in rows]
    with (args.directory/metadata_asset['filename']).open(encoding='utf-8',newline='') as f:metadata=list(csv.DictReader(f,delimiter='\t'))
    report,subjects=audit_original_flow_link(ids,names[1:],values,metadata,plan)
    roles=prospective_donor_roles(subjects,plan) if report['original_percent_link_verified'] else None
    output=Path('runs/data-audits')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'protocol':plan,'protocol_sha256':sha256_file(args.protocol),'source_manifest_sha256':sha256_file(manifest),
            'original_metadata_manifest_sha256':sha256_file(original),'verified_source_sha256':verified,
            'r_export_source_sha256':sha256_file(caller),'rscript':str(args.rscript),'audit_output_budget':budget}
    (output/'config.json').write_text(json.dumps(config,indent=2));(output/'target-link.json').write_text(json.dumps(report,indent=2))
    if roles is not None:(output/'donor-roles.json').write_text(json.dumps(roles,indent=2))
    (output/'r-stderr.txt').write_text(result.stderr)
    artifacts={f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.iterdir() if f.is_file() and f.name!='config.json'}
    if sum(v['size'] for v in artifacts.values())>budget['maximum_output_bytes']:raise ValueError('Audit exceeded declared small output payload')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'target_link_verified':report['original_percent_link_verified'],
          'donor_roles_frozen':roles is not None,'model_fit_performed':False,'artifacts':artifacts}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
