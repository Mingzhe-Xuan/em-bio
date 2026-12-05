"""Exact input-ID preparation for the unmodified native Geneformer tokenizer."""
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from .download import sha256_file


def verify_native_install(directory, manifest_path):
    directory=Path(directory);spec=json.loads(Path(manifest_path).read_text());verified={}
    if spec['repository']!='ctheodoris/Geneformer' or spec['revision']!='1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5':
        raise ValueError('Exact pinned native Geneformer source required')
    for row in spec['assets']:
        if not row['path'].startswith('geneformer/'):continue
        relative=Path(row['path'].split('/',1)[1])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Safe native source paths required')
        p=directory/relative
        if p.is_symlink() or p.stat().st_size!=row['size'] or sha256_file(p)!=row['sha256']:
            raise ValueError('Installed native Geneformer source integrity failed')
        verified[row['path']]=row['sha256']
    if not verified:raise ValueError('Complete native source members required')
    return {'revision':spec['revision'],'source_manifest_sha256':sha256_file(manifest_path),'verified_installed_files':verified}


def prepare_ensembl_counts(counts, gene_ids, symbol_to_ensembl, native_mapping, native_tokens):
    x=sparse.csr_matrix(counts);genes=np.asarray(gene_ids,dtype=str)
    if (genes.ndim!=1 or len(set(genes))!=len(genes) or x.shape[1]!=len(genes)
            or not np.isfinite(x.data).all() or np.any(x.data<0) or np.any(x.data!=np.rint(x.data))):
        raise ValueError('Unique source genes and finite nonnegative integer raw counts required')
    original=[];final=[]
    for gene in genes:
        candidate=gene if re.fullmatch(r'ENSG\d+(\.\d+)?',gene) else symbol_to_ensembl.get(gene)
        ensembl=candidate.split('.')[0] if candidate and re.fullmatch(r'ENSG\d+(\.\d+)?',candidate) else None
        original.append(ensembl)
        mapped=native_mapping.get(ensembl) if ensembl else None
        final.append(mapped if mapped in native_tokens and mapped.startswith('ENSG') else None)
    initial=np.asarray(sorted({g for g in original if g is not None}),dtype=str)
    features=np.asarray(sorted({g for g in final if g is not None}),dtype=str)
    if not len(initial) or not len(features):raise ValueError('Positive overlap with the native tokenizer vocabulary required')
    a={g:i for i,g in enumerate(initial)};b={g:i for i,g in enumerate(features)}
    columns=np.asarray([a.get(g,-1) for g in original]);visible=columns>=0
    transform=sparse.csr_matrix((np.ones(visible.sum(),dtype=np.int64),(np.flatnonzero(visible),columns[visible])),shape=(len(genes),len(initial)))
    prepared=(x@transform).tocsr()
    index=np.asarray([b.get(g,-1) for g in final],dtype=np.int64);mapped=index>=0
    totals=np.asarray(x.sum(axis=1)).ravel();mapped_counts=np.asarray(x[:,mapped].sum(axis=1)).ravel()
    if np.any(totals<=0) or np.any(mapped_counts<=0):raise ValueError('Every row needs positive original and native expression')
    np.testing.assert_array_equal(np.asarray(prepared.sum(axis=1)).ravel(),np.asarray(x[:,visible].sum(axis=1)).ravel())
    vocabulary={'source_gene_ids':genes,'feature_ids':features,'source_gene_to_feature':index,'visible_mask':mapped}
    coverage={'source_genes':len(genes),'pre_tokenizer_ensembl_ids':len(initial),'native_features':len(features),
              'mapped_library_fraction':(mapped_counts/totals).tolist(),'unresolved_source_genes':genes[~mapped].tolist(),
              'policy':'Exact original Ensembl without version or exact publisher symbol dictionary; merge identical original IDs; native default mapping/collapse still runs; no guessed IDs or target labels'}
    return prepared,initial,totals,vocabulary,coverage


def original_task_blocks(dataset):
    blocks=[]
    if dataset=='cellbench':
        from .cellbench_task import load_cellbench_cache,split_cellbench_records
        from .cellbench import COMPONENTS
        path=Path('configs/cellbench-counts-pilot-v1.json');plan=json.loads(path.read_text())
        data,_,done=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
        for tech in plan['platforms']:
            item=data[tech];pools=[];pool_ids=[]
            for amount in plan['held_amounts_pg']:
                fold=split_cellbench_records(item['records'],item['fractions'],amount,plan['split'])
                if not fold['eligible']:raise ValueError('All original CellBench folds required')
                for k,component in enumerate(COMPONENTS):
                    refs=fold['roles']['reference'];rows=refs[fold['pure_components'][refs]==k]
                    pools.append(sparse.csr_matrix(item['counts'][rows].sum(axis=0)))
                    pool_ids.append(tech+'_heldpg_'+str(amount).replace('.','p')+':'+component)
            ids=[tech+':'+r['cell_id'] for r in item['records']]
            blocks.append({'name':tech,'counts':sparse.vstack([item['counts']]+pools,format='csr'),'gene_ids':item['gene_ids'],
                           'sample_ids':ids+pool_ids,'kinds':['measured']*len(ids)+['reference-pooled']*len(pool_ids)})
    elif dataset=='gse220605':
        from .independent_task import load_independent_cache
        path=Path('configs/independent-cellmix-v1.json');plan=json.loads(path.read_text());data,folds,done=load_independent_cache(plan)
        refs=folds[plan['mixtures'][0]]['reference'];x=sparse.csr_matrix(data['values'])
        for fold in folds.values():np.testing.assert_array_equal(refs,fold['reference'])
        pools=[sparse.csr_matrix(x[refs[data['pure_components'][refs]==k]].sum(axis=0)) for k in range(len(plan['component_order']))]
        ids=data['sample_ids'].tolist();pool_ids=['pure-pooled:'+c for c in plan['component_order']]
        blocks.append({'name':'gse220605','counts':sparse.vstack([x]+pools,format='csr'),'gene_ids':data['gene_ids'],
                       'sample_ids':ids+pool_ids,'kinds':['measured']*len(ids)+['reference-pooled']*len(pool_ids)})
    else:raise ValueError('Original frozen mixture task required')
    return blocks,{'protocol_sha256':sha256_file(path),'source_config_sha256':done['config_sha256']}


def load_native_token_cache(directory):
    from datasets import load_from_disk
    directory=Path(directory);c=json.loads((directory/'config.json').read_text());d=json.loads((directory/'completed.json').read_text())
    status=json.loads(Path('logs/job-'+d['job_id']+'-status.json').read_text())
    if (status['exit_code']!=0 or status['source_commit']!=d['commit'] or c['commit']!=d['commit']
            or c['job_id']!=d['job_id'] or sha256_file(directory/'config.json')!=d['config_sha256']
            or c['model_version'] not in ('V1','V2') or not {'axes.npz','coverage.json'}<=set(d['artifacts'])):
        raise ValueError('Exact independently successful native tokenizer cache required')
    for name,r in d['artifacts'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Safe native cache artifacts required')
        p=directory/relative
        if p.is_symlink() or p.stat().st_size!=r['size'] or sha256_file(p)!=r['sha256']:
            raise ValueError('Full native token cache integrity required')
    with np.load(directory/'axes.npz',allow_pickle=False) as z:axes={k:z[k] for k in z.files}
    data=load_from_disk(str(directory/'tokens.dataset'));ids=axes['sample_ids'].tolist();kinds=axes['kinds'].tolist()
    if (set(data.column_names)!={'sample_id','kind','input_ids','length'} or data['sample_id']!=ids or data['kind']!=kinds
            or len(set(ids))!=len(ids) or len(ids)!=d['total_samples'] or kinds.count('measured')!=d['measured_samples']
            or kinds.count('reference-pooled')!=d['pure_reference_pools']
            or kinds.count('reference-individual')!=d.get('individual_reference_samples',0)
            or not set(kinds)<=set(('measured','reference-pooled','reference-individual'))
            or ('reference-individual' in kinds and c['dataset']!='morandini-raw-flow-observables')
            or any(n!=len(t) or n<1 or n>c['tokenizer']['model_input_size'] for n,t in zip(data['length'],data['input_ids']))):
        raise ValueError('Complete exact label-free native token row axes required')
    return data,axes,c,d
