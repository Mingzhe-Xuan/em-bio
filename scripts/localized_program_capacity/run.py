"""Slurm-only post hoc finite-family oracle capacity, never an inference method."""
import argparse
import gzip
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-localized-program-capacity-v1.json'))
    parser.add_argument('--parent-input',type=Path,required=True);parser.add_argument('--parent-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual capacity diagnostics require Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT']!=args.expected_source:raise ValueError('Exact submitted source required')
    from emfm.data.download import sha256_file
    from emfm.evaluation.localized_program_capacity import diagnose_capacity
    from emfm.evaluation.program_screen.evaluate import write_json
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text());parent=plan['parent']
    if args.parent_input.is_symlink() or not args.parent_input.resolve().is_relative_to(root/'runs'/parent['category']) or args.parent_status.is_symlink():raise ValueError('Owned original parent required')
    if sha256_file(args.parent_input/'completed.json')!=parent['manifest_sha256'] or sha256_file(args.parent_status)!=parent['status_sha256']:raise ValueError('Frozen parent/status digests required')
    record=json.loads((args.parent_input/'completed.json').read_text());status=json.loads(args.parent_status.read_text())
    if (not record['complete'] or status['exit_code']!=0 or record['job_id']!=status['job_id'] or record['source_commit']!=status['source_commit']
        or record['source_commit']!=parent['source_commit'] or record['protocol_sha256']!=sha256_file(Path(parent['protocol']))):raise ValueError('Independent successful source/protocol/status required')
    for name,info in record['artifacts'].items():
        p=args.parent_input/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete parent artifacts required')
    def lines(name,packed=False):
        with (gzip.open(args.parent_input/name,'rt') if packed else (args.parent_input/name).open()) as stream:return [json.loads(line) for line in stream]
    result=diagnose_capacity(json.loads((args.parent_input/'cases.json').read_text()),lines('fit-events.jsonl.gz',True),
        json.loads((args.parent_input/'source-catalogue-audits.json').read_text()),lines('fold-scores.jsonl.gz',True),lines('predictions.jsonl'),plan)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-localized-program-capacity',args.run_id,estimated_output_bytes=4*2**20,scratch_bytes=64*2**20)
    config={'job_id':os.environ['SLURM_JOB_ID'],'source_commit':args.expected_source,'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    write_json(output/'config.json',config);write_json(output/'summary.json',result['summary']);write_json(output/'case-capacity-diagnostics.json',result['case_diagnostics'])
    with gzip.open(output/'all-parent-and-oracle-rows.jsonl.gz','xt',encoding='utf-8') as stream:
        from emfm.evaluation.program_screen.evaluate import serializable
        for row in result['all_rows']:stream.write(json.dumps(row,default=serializable,allow_nan=False)+'\n')
    completed={**config,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.iterdir() if p.is_file()}}
    write_json(output/'completed.json',completed)
    print(json.dumps({'complete':True,'output':str(output),'cases':result['summary']['original_cases'],'oracle_diagnostic_only':True,'new_fit_calls':0}),flush=True)


if __name__=='__main__':main()
