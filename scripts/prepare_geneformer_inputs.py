"""Use the pinned native Geneformer tokenizer for the original mixture tasks."""
import argparse
import json
import os
from pathlib import Path
import pickle
import tempfile
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('cellbench','gse220605','morandini-raw-flow-observables'),required=True)
    p.add_argument('--model-version',choices=('V1','V2'),required=True)
    p.add_argument('--clinical-plan',type=Path,default=Path('configs/clinical-native-inputs-v1.json'))
    p.add_argument('--storage-root',type=Path)
    p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real native tokenization requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import anndata
    import numpy as np
    import pandas as pd
    from datasets import concatenate_datasets
    import geneformer
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_inputs import verify_native_install,prepare_ensembl_counts,original_task_blocks
    started=perf_counter();base=Path(geneformer.__file__).parent
    installed=verify_native_install(base,'configs/geneformer-native-source.json')
    tokenizer=geneformer.TranscriptomeTokenizer(custom_attr_name_dict={'sample_id':'sample_id','kind':'kind'},
            nproc=1,chunk_size=128,model_version=args.model_version)
    dictionary=geneformer.ENSEMBL_DICTIONARY_FILE_30M if args.model_version=='V1' else geneformer.ENSEMBL_DICTIONARY_FILE
    with open(dictionary,'rb') as f:mapping=pickle.load(f)
    if not isinstance(mapping,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in mapping.items()):
        raise ValueError('Exact publisher plain symbol dictionary required')
    if args.dataset=='morandini-raw-flow-observables':
        from emfm.data.clinical_native import clinical_native_blocks
        blocks,source=clinical_native_blocks(args.clinical_plan)
    else:blocks,source=original_task_blocks(args.dataset)
    storage=None
    if args.storage_root:
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'geneformer-inputs',args.run_id,estimated_output_bytes=128*1024**2)
    else:
        output=Path('runs/geneformer-inputs')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'model_version':args.model_version,'source':source,'installed_native':installed,'persistent_storage':storage,
        'symbol_dictionary_sha256':sha256_file(dictionary),'tokenizer':{'model_input_size':tokenizer.model_input_size,
        'special_token':tokenizer.special_token,'collapse_gene_ids':tokenizer.collapse_gene_ids,'keep_counts':tokenizer.keep_counts},
        'scope':'Native tokenizer input preparation only; no model loading, embedding, task fitting or comparison result'}
    (output/'config.json').write_text(json.dumps(config,indent=2));datasets=[];ids=[];kinds=[];coverage={}
    for block in blocks:
        folder=output/block['name'];folder.mkdir()
        x,genes,totals,vocabulary,record=prepare_ensembl_counts(block['counts'],block['gene_ids'],mapping,tokenizer.gene_mapping_dict,tokenizer.gene_token_dict)
        np.savez_compressed(folder/'vocabulary.npz',**vocabulary);coverage[block['name']]=record
        obs=pd.DataFrame({'sample_id':block['sample_ids'],'kind':block['kinds'],'n_counts':totals},index=block['sample_ids'])
        var=pd.DataFrame({'ensembl_id':genes},index=genes)
        with tempfile.TemporaryDirectory(prefix='native-input-',dir=folder) as temporary:
            path=Path(temporary)/'input.h5ad';anndata.AnnData(x,obs=obs,var=var).write_h5ad(path)
            cells,metadata,counts=tokenizer.tokenize_anndata(path)
            if metadata['sample_id']!=block['sample_ids'] or metadata['kind']!=block['kinds'] or len(cells)!=len(block['sample_ids']):
                raise ValueError('Every original measured/pure pool row must survive native tokenization in exact order')
            dataset=tokenizer.create_dataset(cells,metadata,counts)
        if dataset['sample_id']!=block['sample_ids'] or any(n<1 or n>tokenizer.model_input_size for n in dataset['length']):
            raise ValueError('Complete finite-length native token sequences in exact source order required')
        datasets.append(dataset);ids.extend(block['sample_ids']);kinds.extend(block['kinds'])
        print('native_geneformer_tokenized='+block['name'],flush=True)
    combined=concatenate_datasets(datasets)
    if combined['sample_id']!=ids or len(set(ids))!=len(ids):raise ValueError('Combined native sample axis must be unique and exact')
    combined.save_to_disk(str(output/'tokens.dataset'))
    np.savez_compressed(output/'axes.npz',sample_ids=np.asarray(ids),kinds=np.asarray(kinds))
    (output/'coverage.json').write_text(json.dumps(coverage,indent=2))
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'measured_samples':kinds.count('measured'),
          'pure_reference_pools':kinds.count('reference-pooled'),'individual_reference_samples':kinds.count('reference-individual'),
          'total_samples':len(ids),'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
