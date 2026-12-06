"""Slurm-only RNA-sampling-order context fraction screen."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-rna-sampling-context-v1.json'))
    parser.add_argument('--raw-input',type=Path,required=True)
    parser.add_argument('--raw-status',type=Path,required=True)
    parser.add_argument('--baseline-screen',type=Path,required=True)
    parser.add_argument('--baseline-status',type=Path,required=True)
    parser.add_argument('--eligibility-input',type=Path,required=True)
    parser.add_argument('--eligibility-status',type=Path,required=True)
    parser.add_argument('--coupled-screen',type=Path,required=True)
    parser.add_argument('--coupled-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual RNA-sampling context requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_screen.inputs import validated_input
    from emfm.evaluation.rna_sampling_context import run_rna_sampling_screen
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root)
    for path,category in [(args.raw_input,'deconvolution-program-inputs'),(args.baseline_screen,'deconvolution-program-screen'),(args.eligibility_input,'deconvolution-context-transfer'),(args.coupled_screen,'deconvolution-coupled-context')]:
        if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/category):raise ValueError('Exact task-owned raw/screen inputs required')
    plan=json.loads(args.plan.read_text())
    source_plan=json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())
    raw=validated_input(args.raw_input,plan['raw_input']['manifest_sha256'],args.raw_status,
                        plan['raw_input']['status_sha256'],source_plan['asset']['sha256'])
    if raw['source_commit']!=plan['raw_input']['source_commit']:raise ValueError('Original raw producer source required')
    screen_manifest=args.baseline_screen/'completed.json'
    if (sha256_file(screen_manifest)!=plan['baseline_screen']['manifest_sha256']
            or sha256_file(args.baseline_status)!=plan['baseline_screen']['status_sha256']):raise ValueError('Exact successful original screen/status hashes required')
    parent=json.loads(screen_manifest.read_text());status=json.loads(args.baseline_status.read_text())
    if (not parent['complete'] or status['exit_code']!=0 or parent['job_id']!=status['job_id']
            or parent['source_commit']!=status['source_commit'] or parent['source_commit']!=plan['baseline_screen']['source_commit']
            or parent['input_manifest_sha256']!=plan['raw_input']['manifest_sha256']
            or parent['protocol_sha256']!=sha256_file(Path(plan['baseline_protocol']))):raise ValueError('Independent complete frozen baseline with identical raw source required')
    for name,info in parent['artifacts'].items():
        p=args.baseline_screen/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('All original baseline artifacts must retain full SHA')
    cohort=json.loads((args.baseline_screen/'cohort.json').read_text())
    frozen={'cohort':cohort,'cases':json.loads((args.baseline_screen/'cases.json').read_text()),
            'predictions':[json.loads(line) for line in (args.baseline_screen/'predictions.jsonl').read_text().splitlines()],
            'references':{donor:json.loads((args.baseline_screen/('reference-'+donor+'.json')).read_text()) for donor in cohort['donors']}}
    baseline=json.loads(Path(plan['baseline_protocol']).read_text())
    if plan['fit_settings']!=baseline['fit_settings']:raise ValueError('Original solver gates and reference prior unchanged')
    manifest=args.eligibility_input/'completed.json'
    if sha256_file(manifest)!=plan['eligibility']['manifest_sha256'] or sha256_file(args.eligibility_status)!=plan['eligibility']['status_sha256']:raise ValueError('Exact eligibility provenance required')
    evidence=json.loads(manifest.read_text());terminal=json.loads(args.eligibility_status.read_text())
    if not evidence['complete'] or terminal['exit_code']!=0 or evidence['job_id']!=terminal['job_id'] or evidence['source_commit']!=terminal['source_commit'] or evidence['source_commit']!=plan['eligibility']['source_commit']:raise ValueError('Independently successful eligibility required')
    for name,info in evidence['artifacts'].items():
        p=args.eligibility_input/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete eligibility artifacts must retain full SHA')
    manifest=args.coupled_screen/'completed.json'
    if sha256_file(manifest)!=plan['coupled_screen']['manifest_sha256'] or sha256_file(args.coupled_status)!=plan['coupled_screen']['status_sha256']:raise ValueError('Exact completed coupled-screen provenance required')
    evidence=json.loads(manifest.read_text());terminal=json.loads(args.coupled_status.read_text())
    if not evidence['complete'] or terminal['exit_code']!=0 or evidence['job_id']!=terminal['job_id'] or evidence['source_commit']!=terminal['source_commit'] or evidence['source_commit']!=plan['coupled_screen']['source_commit']:raise ValueError('Independent coupled-screen success required')
    for name,info in evidence['artifacts'].items():
        p=args.coupled_screen/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('All coupled-screen artifacts require full SHA')
    frozen['coupled_predictions']=[json.loads(line) for line in (args.coupled_screen/'predictions.jsonl').read_text().splitlines()]
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-rna-sampling-context',args.run_id,
                                          estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
            'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    counts=sparse.load_npz(args.raw_input/'counts-cells-by-genes.npz')
    metadata=pd.read_csv(args.raw_input/'metadata.csv.gz')
    summary=run_rna_sampling_screen(counts,metadata,baseline,plan,frozen,output)
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'fit_calls':summary['actual_fits'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
