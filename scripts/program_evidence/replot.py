"""Slurm-only layout repair and descriptive report from a frozen successful run."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--status',type=Path,required=True)
    p.add_argument('--parent-source',required=True);p.add_argument('--parent-manifest-sha256',required=True)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--expected-source',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Real scientific replot and report require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.program_evidence.figures import plot
    from emfm.evaluation.program_evidence.summary import summarize
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if (a.parent.is_symlink() or not a.parent.resolve().is_relative_to(root/'runs'/'deconvolution-program-evidence')
            or a.status.is_symlink() or not a.status.resolve().is_relative_to(Path.cwd()/'logs')):
        raise ValueError('Owned original evidence parent and status required')
    parent=validated_method_run(a.parent,a.status,a.parent_source,a.parent_manifest_sha256)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-program-evidence-figures',a.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=256*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
            'parent_source':a.parent_source,'parent_job_id':parent['job_id'],
            'parent_manifest_sha256':a.parent_manifest_sha256,'storage':storage,
            'numerical_models_and_enrichment_recomputed':False}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    names=['case_evidence.json','source_response.tsv','query_amplitudes.tsv','heldout_response.tsv','enrichment_all.tsv']
    for name in names:
        shutil.copyfile(a.parent/name,output/name)
        if sha256_file(output/name)!=parent['artifacts'][name]['sha256']:
            raise ValueError('Copied scientific tables must remain byte-identical')
    summary=summarize(a.parent,output)
    files=plot(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'figure_files':len(files),'artifacts':{
        path.name:{'size':path.stat().st_size,'sha256':sha256_file(path)} for path in output.iterdir() if path.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'figure_files':len(files),'summary':summary}),flush=True)


if __name__=='__main__':main()
