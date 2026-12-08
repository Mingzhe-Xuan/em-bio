"""Slurm-only, independent-cell state-mixture grid for one original held-out donor."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-state-mixture-v1.json'))
    p.add_argument('--layout',type=Path,required=True);p.add_argument('--layout-sha256',required=True)
    p.add_argument('--donor',required=True)
    for name in ['source-cache','archive-cache','rscript','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual biological generation, fitting and evaluation require Slurm and exact submitted source')
    import pandas as pd
    import sys
    from importlib.metadata import version
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.fixed_rna_mechanism.inputs import load_case
    from emfm.evaluation.fixed_rna_mechanism.study import run_case
    from emfm.evaluation.state_mixture.generation import split_profiles,make_builder
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2]
    plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text())
    if a.donor not in settings['donors']:raise ValueError('One of the eight original paired donors required')
    model_path=code/settings['model_plan']
    if sha256_file(model_path)!=settings['model_plan_sha256']:raise ValueError('Frozen original model budget and settings required')
    model_plan=json.loads(model_path.read_text())
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Frozen explicit original-parent layout required')
    layout=json.loads(a.layout.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root);parents={}
    for name,spec in settings['parents'].items():
        directory,status=Path(layout[name]['directory']),Path(layout[name]['status'])
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Exact owned original producer and durable status SHA required')
        if name=='input-bundle':index,record=validated_bundle(directory,status,spec['source'],spec['manifest_sha256'])
        else:record=validated_method_run(directory,status,spec['source'],spec['manifest_sha256'])
        if 'protocol_sha256' in spec and record['protocol_sha256']!=spec['protocol_sha256']:
            raise ValueError('Each original producer must retain its own protocol pin')
        parents[name]=directory
    cohort=json.loads((parents['baseline']/'cohort.json').read_text())
    if cohort['donors']!=settings['donors'] or cohort['condition_order']!=settings['paired_conditions']:
        raise ValueError('Complete unchanged original donor and condition axes required')
    old=json.loads((code/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
    counts=sparse.load_npz(parents['raw']/'counts-cells-by-genes.npz')
    metadata=pd.read_csv(parents['raw']/'metadata.csv.gz')
    case,context,control,stimulated,truth,strata,audit=load_case(
        parents,index,counts,metadata,settings,a.donor,cohort,old['metadata_fields'],
        pseudocount=model_plan['biological_reference_pseudocount']['kang'])
    splits,split_audit=split_profiles(counts,metadata,old['metadata_fields'],case,settings['paired_conditions'],seed=settings['split_seed'])
    builder=make_builder(splits,settings['paired_conditions'],pseudocount=settings['pseudocount'])
    audit.update(independent_cell_split=split_audit,response_half_not_used_for_generation=True,learned_programs_not_used_for_generation=True)
    # Existing author wrappers load these two manifests relative to canonical CWD.
    # Refuse a changed live manifest rather than let a queued job silently drift.
    def check_manifests():
        for filename,digest in settings['baseline_manifest_sha256'].items():
            if sha256_file(code/filename)!=digest or sha256_file(Path.cwd()/filename)!=digest:
                raise ValueError('Frozen author manifest changed during the experiment')
    class PinnedProvider:
        def __init__(self,name):
            check_manifests();self.provider=Provider(name,a.source_cache,a.archive_cache,a.rscript)
        def infer(self,*args,**kwargs):
            check_manifests();return self.provider.infer(*args,**kwargs)
    providers={name:PinnedProvider(name) for name in settings['external_methods']}
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-state-mixture',a.run_id,
        estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
            'protocol_sha256':sha256_file(plan_path),'layout_sha256':a.layout_sha256,
            'model_plan_sha256':settings['model_plan_sha256'],'donor':a.donor,'storage':storage,
            'python':sys.version,'packages':{name:version(name) for name in ['numpy','scipy','pandas','cvxpy']},
            'original_main_method_replaced':False,'inference_never_receives_generation_truth':True}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=run_case(case,context,control,stimulated,truth,strata,settings,model_plan,providers,output,input_audit=audit,query_builder=builder)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
