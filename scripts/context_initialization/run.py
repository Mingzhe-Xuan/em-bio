"""Slurm-only source-pinned four-start initialization diagnostic."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-context-initialization-v1.json'))
    for prefix in ['raw','baseline','coupled','sampling','regression']:
        parser.add_argument('--'+prefix+('-input' if prefix=='raw' else '-screen'),type=Path,required=True)
        parser.add_argument('--'+prefix+'-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual initialization diagnostic requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_screen.inputs import validated_input
    from emfm.evaluation.context_initialization import run_initialization_study
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    if args.raw_input.is_symlink() or not args.raw_input.resolve().is_relative_to(root/'runs'/'deconvolution-program-inputs'):raise ValueError('Owned original raw path required')
    asset=json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())['asset']['sha256']
    raw=validated_input(args.raw_input,plan['raw_input']['manifest_sha256'],args.raw_status,plan['raw_input']['status_sha256'],asset)
    if raw['source_commit']!=plan['raw_input']['source_commit']:raise ValueError('Original raw producer required')
    def parent(path,status,requirement,category,protocol):
        if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/category) or status.is_symlink():raise ValueError('Owned nonsymlink parent/status required')
        if sha256_file(path/'completed.json')!=requirement['manifest_sha256'] or sha256_file(status)!=requirement['status_sha256']:raise ValueError('Frozen parent/status hashes required')
        record=json.loads((path/'completed.json').read_text());terminal=json.loads(status.read_text())
        if (not record['complete'] or terminal['exit_code']!=0 or record['job_id']!=terminal['job_id']
                or record['source_commit']!=terminal['source_commit'] or record['source_commit']!=requirement['source_commit']
                or record['protocol_sha256']!=sha256_file(Path(protocol))):raise ValueError('Independent successful frozen parent source/protocol required')
        for name,info in record['artifacts'].items():
            p=path/name
            if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete parent payload SHA required')
        return record
    base=parent(args.baseline_screen,args.baseline_status,plan['baseline_screen'],'deconvolution-program-screen',plan['baseline_protocol'])
    if base['input_manifest_sha256']!=plan['raw_input']['manifest_sha256']:raise ValueError('Original baseline raw source required')
    parent(args.coupled_screen,args.coupled_status,plan['coupled_screen'],'deconvolution-coupled-context',plan['coupled_protocol'])
    parent(args.sampling_screen,args.sampling_status,plan['sampling_screen'],'deconvolution-rna-sampling-context',plan['sampling_protocol'])
    parent(args.regression_screen,args.regression_status,plan['regression_screen'],'deconvolution-rna-sampling-context',plan['regression_protocol'])
    baseline=json.loads(Path(plan['baseline_protocol']).read_text())
    if any(json.loads(Path(plan[key]).read_text())['fit_settings']!=plan['fit_settings'] for key in ['baseline_protocol','sampling_protocol','regression_protocol']):raise ValueError('All original final gates and budgets unchanged')
    cohort=json.loads((args.baseline_screen/'cohort.json').read_text())
    frozen={'cohort':cohort,'cases':json.loads((args.baseline_screen/'cases.json').read_text()),
        'references':{donor:json.loads((args.baseline_screen/('reference-'+donor+'.json')).read_text()) for donor in cohort['donors']},
        'coupled_cases':json.loads((args.coupled_screen/'cases.json').read_text()),
        'sampling_cases':json.loads((args.sampling_screen/'cases.json').read_text()),
        'regression_cases':json.loads((args.regression_screen/'cases.json').read_text()),
        'sampling_fits':[json.loads(line) for line in (args.sampling_screen/'fit-traces.jsonl').read_text().splitlines()],
        'regression_fits':[json.loads(line) for line in (args.regression_screen/'fit-traces.jsonl').read_text().splitlines()]}
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-context-initialization',args.run_id,
                                        estimated_output_bytes=128*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    counts=sparse.load_npz(args.raw_input/'counts-cells-by-genes.npz');metadata=pd.read_csv(args.raw_input/'metadata.csv.gz')
    summary=run_initialization_study(counts,metadata,baseline,plan,frozen,output)
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'actual_fits':summary['actual_fits'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
