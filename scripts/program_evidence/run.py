"""Slurm-only optional interpretation of original biological programs."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-program-evidence-v1.json'))
    parser.add_argument('--layout',type=Path,required=True)
    parser.add_argument('--layout-sha256',required=True)
    parser.add_argument('--annotation-manifest',type=Path,required=True)
    parser.add_argument('--annotation-sha256',required=True)
    parser.add_argument('--annotation-root',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--expected-source',required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--plots',action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != args.expected_source:
        parser.error('Biological aggregation, enrichment and scientific figures require Slurm and exact source')
    import pandas as pd
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.program_evidence.annotations import frozen_annotations
    from emfm.evaluation.program_evidence.study import run_study
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code = Path(__file__).resolve().parents[2]
    plan_path = args.plan if args.plan.is_absolute() else code/args.plan
    settings = json.loads(plan_path.read_text())
    if sha256_file(args.layout) != args.layout_sha256:
        raise ValueError('Exact original-parent layout SHA required')
    layout = json.loads(args.layout.read_text())
    root = validated_persistent_root(Path.cwd(),args.storage_root)
    parents = {}
    for name,spec in settings['parents'].items():
        entry = layout[name]
        directory,status = Path(entry['directory']),Path(entry['status'])
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status) != spec['status_sha256']):
            raise ValueError('Owned immutable original parent and status SHA required')
        record = validated_method_run(directory,status,spec['source'],spec['manifest_sha256'])
        if 'job_id' in spec and record['job_id'] != spec['job_id']:
            raise ValueError('Original producer job identity required')
        parents[name] = directory
    if (args.annotation_root.is_symlink() or not args.annotation_root.resolve().is_relative_to(root/'cache')):
        raise ValueError('Owned annotation cache required')
    databases,annotation_audit = frozen_annotations(args.annotation_manifest,args.annotation_sha256,args.annotation_root)
    source_plan = json.loads((code/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
    old_plan = json.loads((code/'configs/deconvolution-count-supported-programs-v1.json').read_text())
    cohort = json.loads((parents['baseline']/'cohort.json').read_text())
    features = pd.read_csv(parents['raw']/'genes.csv.gz')
    if not np.array_equal(features['gene_position'].to_numpy(),np.arange(len(features))):
        raise ValueError('Original full gene-position axis required')
    datasets = {}
    for name,parent,fields,donors,symbols in [
            ('kang',parents['raw'],source_plan['metadata_fields'],cohort['donors'],features['SYMBOL'].fillna('').tolist()),
            ('baron',parents['baron'],{'donor':'donor','condition':'condition','type':'cell_type'},
             json.loads((code/'configs/deconvolution-baron-context-validation-v1.json').read_text())['donors'],
             json.loads((parents['baron']/'genes.json').read_text()))]:
        counts = sparse.load_npz(parent/'counts-cells-by-genes.npz')
        if counts.shape[1] != len(symbols):
            raise ValueError('Original count and feature axes required')
        datasets[name] = {'counts':counts,'metadata':pd.read_csv(parent/'metadata.csv.gz'),
                          'symbols':symbols,'fields':fields,'donors':donors,
                          'pseudocount':old_plan['biological_reference_pseudocount'][name]}
    output,storage = persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-program-evidence',args.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=512*2**20)
    record = {'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
              'protocol_sha256':sha256_file(plan_path),'layout_sha256':args.layout_sha256,
              'annotation_manifest_sha256':args.annotation_sha256,'annotations':annotation_audit,
              'storage':storage,'plots_requested':args.plots}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary = run_study(parents['main-biology'],datasets,databases,settings,output)
    if args.plots:
        from emfm.evaluation.program_evidence.figures import plot
        plot(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.iterdir() if p.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__ == '__main__':
    main()
