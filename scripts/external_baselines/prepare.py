"""Slurm-only original four-benchmark input assembly; no new mixtures."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['raw','baseline','kang','baron','pancreas','profile','coherent','program']:
        p.add_argument('--'+name+'-input',type=Path,required=True);p.add_argument('--'+name+'-status',type=Path,required=True)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=args.expected_source:
        p.error('Actual four-benchmark preparation requires Slurm and exact source')
    import gzip
    import pandas as pd
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.external_baselines.inputs import biological_folds,native_folds,save_folds
    from emfm.evaluation.type_gain_programs.replay import load_biological_cases
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    plan=json.loads(Path('configs/deconvolution-type-gain-source-v1.json').read_text())
    root=validated_persistent_root(Path.cwd(),args.storage_root)
    cases=load_biological_cases(args,plan,root)
    genes={'kang':pd.read_csv(args.raw_input/'genes.csv.gz')['ENSEMBL'].fillna('').astype(str).tolist(),
           'baron':json.loads((args.baron_input/'genes.json').read_text())}
    count_plan=json.loads(Path(plan['original_count_protocol']).read_text())
    folds=biological_folds(cases,genes,count_plan['biological_reference_pseudocount'])
    for dataset in ['cellbench','gse220605']:
        tasks,parent,_,metadata=original_mixture_tasks(dataset);groups=None
        if dataset=='cellbench':
            groups={}
            for platform in parent['platforms']:
                with gzip.open(Path(parent['cache_directory'])/platform/'metadata.jsonl.gz','rt') as f:
                    records=[json.loads(line) for line in f]
                groups[platform]=[format(float(r['source_metadata']['mRNA_amount']),'.8g') for r in records]
        folds+=native_folds(tasks,dataset,metadata,groups)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'external-baseline-inputs',args.run_id,estimated_output_bytes=2*2**30,scratch_bytes=512*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,
        'protocol':'configs/external-baselines-v1.json','protocol_sha256':sha256_file(Path('configs/external-baselines-v1.json'))}
    (output/'config.json').write_text(json.dumps(record,indent=2));index=save_folds(folds,output)
    summary={'folds':len(index),'by_dataset':{d:sum(r['dataset']==d for r in index) for d in ['kang','baron','cellbench','gse220605']},'new_benchmark':False,'new_training_labels':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.rglob('*') if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
