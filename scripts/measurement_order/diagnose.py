"""Slurm-only complete-parent numerical eligibility diagnostic, no refitting."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--status',type=Path,required=True)
    p.add_argument('--expected-parent-source',required=True);p.add_argument('--expected-source',required=True)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=args.expected_source:
        p.error('Real query trace diagnostics require Slurm and exact source')
    import gzip
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.evaluation.measurement_order.diagnostic import diagnose
    c=json.loads((args.input/'config.json').read_text());d=json.loads((args.input/'completed.json').read_text());s=json.loads(args.status.read_text())
    if not d['complete'] or s['exit_code'] or not(c['source_commit']==d['source_commit']==s['source_commit']==args.expected_parent_source) or not(c['job_id']==d['job_id']==s['job_id']):
        raise ValueError('Exact successful complete parent required')
    if c['protocol']!=d['protocol'] or c['protocol_sha256']!=d['protocol_sha256'] or sha256_file(Path('configs/deconvolution-measurement-order-query-v1.json'))!=c['protocol_sha256']:
        raise ValueError('Frozen original query protocol required')
    for name,a in d['artifacts'].items():
        q=args.input/name
        if not q.resolve().is_relative_to(args.input.resolve()) or q.stat().st_size!=a['size'] or sha256_file(q)!=a['sha256']:
            raise ValueError('Every complete parent artifact SHA required before trace parsing')
    with gzip.open(args.input/'query-traces.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
    result=diagnose(records)
    out,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-measurement-order-diagnostic',args.run_id,estimated_output_bytes=2**20,scratch_bytes=64*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'parent_job':c['job_id'],'parent_source':c['source_commit'],'storage':storage}
    (out/'config.json').write_text(json.dumps(record,indent=2));(out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(out),'summary':result}),flush=True)


if __name__=='__main__':main()
