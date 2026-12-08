"""Slurm-only original-case query depth and missing-gene sensitivity."""
import argparse,json,os
from pathlib import Path
from functools import partial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-measurement-robustness-v1.json'))
    p.add_argument('--dataset',choices=['kang','baron'],required=True)
    p.add_argument('--scenario',choices=['query_depth','random_gene_loss','marker_gene_loss'],required=True)
    for name in ['layout','archive-cache','rscript','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual query aggregation, perturbations, refits and plots require Slurm and exact source')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.donor_bootstrap.inputs import load_cases
    from emfm.evaluation.donor_bootstrap.fitting import refit
    from emfm.evaluation.program_evidence.study import aggregate_sources
    from emfm.evaluation.measurement_robustness.perturb import LEVELS
    from emfm.evaluation.measurement_robustness.study import run,plots
    from emfm.models.author_emixed import verified_emixed_core
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());protocols={}
    for key,s in settings['protocols'].items():
        path=code/s['file']
        if sha256_file(path)!=s['sha256']:raise ValueError('Exact original protocol bytes required')
        protocols[key]=json.loads(path.read_text())
    bootstrap=protocols['bootstrap'];evidence=protocols['evidence'];model=protocols['model']
    if (settings['levels']!={k:list(v) for k,v in LEVELS.items()} or settings['methods']!=['shared_count4','raw_free','emixed-rna']
            or settings['primary_M']!=4 or len(settings['seeds'])!=5 or len(set(settings['seeds']))!=5):
        raise ValueError('Frozen full perturbation and original method grid required')
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact parent layout required')
    layout=json.loads(a.layout.read_text());specs={**evidence['parents'],**bootstrap['parents']}
    if set(layout)!=set(specs):raise ValueError('All and only original producer paths required')
    root=validated_persistent_root(Path.cwd(),a.storage_root);parents={}
    for key,s in specs.items():
        folder,status=Path(layout[key]['directory']),Path(layout[key]['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/s['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=s['status_sha256']):raise ValueError('Owned exact original parent and status required')
        if key=='input-bundle':index,record=validated_bundle(folder,status,s['source'],s['manifest_sha256'])
        else:record=validated_method_run(folder,status,s['source'],s['manifest_sha256'])
        if 'job_id' in s and record['job_id']!=s['job_id']:raise ValueError('Exact original producer job required')
        if 'protocol_sha256' in s and record['protocol_sha256']!=s['protocol_sha256']:
            raise ValueError('Exact original producer protocol required')
        parents[key]=folder
    author=code/bootstrap['author_manifest'];verified_emixed_core(a.archive_cache,author)
    if sha256_file(author)!=bootstrap['author_manifest_sha256']:raise ValueError('Frozen author source required')
    cases=load_cases(parents['main-biology'],parents['input-bundle'],index,parents['emixed-rna'],bootstrap,model,a.dataset)
    original=json.loads((parents['main-biology']/'cases.json').read_text());by_id={c['case_id']:c for c in original if c['dataset']==a.dataset}
    raw=parents['raw'] if a.dataset=='kang' else parents['baron']
    counts=sparse.load_npz(raw/'counts-cells-by-genes.npz');metadata=pd.read_csv(raw/'metadata.csv.gz')
    fields=json.loads((code/'configs/deconvolution-program-screen-labeled-v2.json').read_text())['metadata_fields'] if a.dataset=='kang' else {'donor':'donor','condition':'condition','type':'cell_type'}
    genes={};query_counts={}
    for case in cases:
        context=case['inference'];c=by_id[context.case_id]
        source,query,_=aggregate_sources(counts,metadata,fields,c,list(context.source_donors))
        if (any(not np.array_equal(x,y) for x,y in zip(source,context.source_by_type))
                or not np.array_equal(query.sum(axis=1),context.observed)
                or not np.allclose(query.sum(axis=0)/query.sum(),case['truth'],atol=1e-12,rtol=0)):
            raise ValueError('Original type-resolved observation/reference and RNA truth must replay')
        genes[context.case_id]=c['genes'];query_counts[context.case_id]=query
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-measurement-robustness',a.run_id,
        estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),
        'layout_sha256':a.layout_sha256,'dataset':a.dataset,'scenario':a.scenario,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    engine=partial(refit,model_plan=model,minimum_training_donors=bootstrap['minimum_training_donors'],archive_cache=a.archive_cache,rscript=a.rscript,author_manifest=author)
    def fit(context,donors,multiplicity):return engine(context,donors=donors,multiplicity=multiplicity)
    summary=run(cases,genes,query_counts,bootstrap,a.dataset,output,fit,settings['seeds'],a.scenario)
    plots(summary['points'],output,a.dataset,a.scenario)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
