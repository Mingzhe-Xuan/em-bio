"""Slurm-only optional nested type-template and common-gene-context screen."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-template-gene-context-v1.json'))
    for prefix in ['raw','baseline','sampling','regression','initialization','capacity','context']:
        parser.add_argument('--'+prefix+('-input' if prefix=='raw' else '-screen'),type=Path,required=True)
        parser.add_argument('--'+prefix+'-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual gene-context screen requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_screen.inputs import validated_input
    from emfm.evaluation.template_gene_context import run_template_gene_context
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    if args.raw_input.is_symlink() or not args.raw_input.resolve().is_relative_to(root/'runs'/'deconvolution-program-inputs'):raise ValueError('Owned raw input required')
    asset=json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())['asset']['sha256']
    raw=validated_input(args.raw_input,plan['raw_input']['manifest_sha256'],args.raw_status,plan['raw_input']['status_sha256'],asset)
    if raw['source_commit']!=plan['raw_input']['source_commit']:raise ValueError('Original raw producer required')
    for name,requirement in plan['parents'].items():
        path=getattr(args,name+'_screen');status=getattr(args,name+'_status')
        if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/requirement['category']) or status.is_symlink():raise ValueError('Owned nonsymlink parent required')
        if sha256_file(path/'completed.json')!=requirement['manifest_sha256'] or sha256_file(status)!=requirement['status_sha256']:raise ValueError('Frozen parent/status SHA required')
        record=json.loads((path/'completed.json').read_text());terminal=json.loads(status.read_text())
        if (not record['complete'] or terminal['exit_code']!=0 or record['job_id']!=terminal['job_id'] or record['source_commit']!=terminal['source_commit']
                or record['source_commit']!=requirement['source_commit'] or record['protocol_sha256']!=sha256_file(Path(requirement['protocol']))):raise ValueError('Independent successful parent source/protocol required')
        for filename,info in record['artifacts'].items():
            p=path/filename
            if Path(filename).name!=filename or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete parent artifact SHA required')
    baseline=json.loads(Path(plan['parents']['baseline']['protocol']).read_text())
    if baseline['fit_settings']!=plan['fit_settings']:raise ValueError('Original solver budget/gates required')
    cohort=json.loads((args.baseline_screen/'cohort.json').read_text())
    frozen={'cohort':cohort,'cases':json.loads((args.baseline_screen/'cases.json').read_text()),
        'predictions':[json.loads(line) for line in (args.baseline_screen/'predictions.jsonl').read_text().splitlines()],
        'references':{d:json.loads((args.baseline_screen/('reference-'+d+'.json')).read_text()) for d in cohort['donors']},'free_fits':[]}
    for name,solver in [('sampling','em'),('regression','direct')]:
        parent=getattr(args,name+'_screen');frozen[name+'_cases']=json.loads((parent/'cases.json').read_text())
        frozen['free_fits'] += [r for r in (json.loads(line) for line in (parent/'fit-traces.jsonl').read_text().splitlines()) if r['method']=='independent_flat' and r['solver']==solver]
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-template-gene-context',args.run_id,estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    counts=sparse.load_npz(args.raw_input/'counts-cells-by-genes.npz');metadata=pd.read_csv(args.raw_input/'metadata.csv.gz')
    summary=run_template_gene_context(counts,metadata,baseline,plan,frozen,output)
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'actual_fits':summary['actual_fits'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
