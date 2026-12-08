"""Slurm-only count-supported source programs on original biological queries."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-count-supported-programs-v1.json'))
    for prefix in ['raw','baseline','kang','baron','pancreas','profile','coherent','program']:
        parser.add_argument('--'+prefix+'-input',type=Path,required=True);parser.add_argument('--'+prefix+'-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual coherent-reference-cone evaluation requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_screen.inputs import validated_input
    from emfm.evaluation.count_supported_programs import run_count_program_study
    from emfm.evaluation.source_precision.inputs import prepare_precision_cases
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    if args.raw_input.is_symlink() or not args.raw_input.resolve().is_relative_to(root/'runs'/'deconvolution-program-inputs'):raise ValueError('Owned original raw input required')
    asset=json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())['asset']['sha256']
    raw=validated_input(args.raw_input,plan['raw_input']['manifest_sha256'],args.raw_status,plan['raw_input']['status_sha256'],asset)
    if raw['source_commit']!=plan['raw_input']['source_commit']:raise ValueError('Original raw producer required')
    for name,requirement in plan['parents'].items():
        path=getattr(args,name+'_input');status=getattr(args,name+'_status')
        if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/requirement['category']) or status.is_symlink():raise ValueError('Owned nonsymlink parent required')
        if sha256_file(path/'completed.json')!=requirement['manifest_sha256'] or sha256_file(status)!=requirement['status_sha256']:raise ValueError('Frozen parent/status SHA required')
        record=json.loads((path/'completed.json').read_text());terminal=json.loads(status.read_text())
        if (not record['complete'] or terminal['exit_code']!=0 or record['job_id']!=terminal['job_id'] or record['source_commit']!=terminal['source_commit']
                or record['source_commit']!=requirement['source_commit'] or record['protocol_sha256']!=sha256_file(Path(requirement['protocol']))):raise ValueError('Independent successful parent source/protocol required')
        for filename,info in record['artifacts'].items():
            p=path/filename
            if Path(filename).name!=filename or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete parent artifact SHA required')
    def parent_records(path):
        cases={r['case_id']:r for r in json.loads((path/'cases.json').read_text())}
        audits={r['case_id']:r for r in json.loads((path/'reference-context-audit.json').read_text())}
        fits={r['case_id']:r for r in (json.loads(line) for line in (path/'fit-traces.jsonl').read_text().splitlines()) if r['method']=='strict_free'}
        return {key:{'case':value,'audit':audits[key],'free':fits[key]} for key,value in cases.items()}
    baseline=json.loads(Path(plan['parents']['baseline']['protocol']).read_text());cohort=json.loads((args.baseline_input/'cohort.json').read_text())
    baron_plan=json.loads(Path(plan['parents']['pancreas']['protocol']).read_text())
    category='deconvolution-source-unit-programs' if plan.get('source_evidence_policy') or plan.get('count_program_model') else 'deconvolution-count-supported-programs'
    if plan.get('program_capacity'):category='deconvolution-program-capacity'
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,category,args.run_id,estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    kang_counts=sparse.load_npz(args.raw_input/'counts-cells-by-genes.npz');kang_meta=pd.read_csv(args.raw_input/'metadata.csv.gz')
    baron_counts=sparse.load_npz(args.baron_input/'counts-cells-by-genes.npz');baron_meta=pd.read_csv(args.baron_input/'metadata.csv.gz')
    cases=prepare_precision_cases(kang_counts,kang_meta,baseline,cohort,parent_records(args.kang_input),
        baron_counts,baron_meta,baron_plan,parent_records(args.pancreas_input))
    import gzip
    with gzip.open(args.profile_input/'fit-traces.jsonl.gz','rt') as stream:
        parent_profile_fits={(r['dataset'],r['case_id'],r['method']):r for r in (json.loads(line) for line in stream) if r['method'] in ['raw_free','old_log_context','program_4']}
    with gzip.open(args.coherent_input/'fit-traces.jsonl.gz','rt') as stream:
        parent_coherent_fits={(r['dataset'],r['case_id'],r['method']):r for r in (json.loads(line) for line in stream) if r['method'] in plan['coherent_controls']}
    with gzip.open(args.program_input/'fit-traces.jsonl.gz','rt') as stream:
        parent_program_fits={(r['dataset'],r['case_id'],r['method']):r for r in (json.loads(line) for line in stream)}
    summary=run_count_program_study(cases,plan,output,parent_profile_fits=parent_profile_fits,parent_coherent_fits=parent_coherent_fits,parent_program_fits=parent_program_fits)
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'prediction_rows':summary['prediction_rows'],'fit_events':summary['new_fit_calls'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
