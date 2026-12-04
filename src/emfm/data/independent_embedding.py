"""Label-free mixed gene-ID alignment and native independent representation integrity."""
import json
from pathlib import Path
import re
import numpy as np
from scipy import sparse
from .download import sha256_file


def align_mixed_native_symbols(counts, gene_ids, mapping, native_symbols):
    x=sparse.csr_matrix(counts);genes=np.asarray(gene_ids,dtype=str);native=set(native_symbols)
    if (x.shape[1]!=len(genes) or len(set(genes))!=len(genes) or not np.isfinite(x.data).all()
            or np.any(x.data<0) or np.any(x.data!=np.rint(x.data))):
        raise ValueError('Unique source gene axis and raw nonnegative integer counts required')
    inverse={}
    for symbol,ensembl in mapping.items():
        if symbol in native:inverse.setdefault(ensembl.split('.')[0],set()).add(symbol)
    assignments=[];ambiguous=[]
    for gene in genes:
        if gene in native and gene in mapping:choices={gene}
        elif re.fullmatch(r'ENSG\d+(\.\d+)?',gene):choices=inverse.get(gene.split('.')[0],set())
        elif gene in mapping:choices=inverse.get(mapping[gene].split('.')[0],set())
        else:choices=set()
        if len(choices)>1:ambiguous.append(str(gene))
        assignments.append(next(iter(choices)) if len(choices)==1 else None)
    symbols=np.asarray(sorted({s for s in assignments if s is not None}),dtype=str)
    if not len(symbols):raise ValueError('No unambiguous native source genes')
    lookup={s:i for i,s in enumerate(symbols)};index=np.asarray([lookup.get(s,-1) for s in assignments]);visible=index>=0
    transform=sparse.csr_matrix((np.ones(visible.sum(),dtype=np.int64),(np.flatnonzero(visible),index[visible])),shape=(len(genes),len(symbols)))
    aligned=(x@transform).tocsr();total=np.asarray(x.sum(axis=1)).ravel();mapped=np.asarray(aligned.sum(axis=1)).ravel()
    if np.any(total<=0) or np.any(mapped<=0):raise ValueError('Positive original and native libraries required')
    vocabulary={'source_gene_ids':genes,'symbols':symbols,'source_gene_to_feature':index,'visible_mask':visible}
    coverage={'source_genes':len(genes),'visible_source_genes':int(visible.sum()),'native_symbols':len(symbols),
        'mapped_library_fraction':(mapped/total).tolist(),'ambiguous_source_genes':ambiguous,
        'aggregated_native_symbols':[str(symbols[i]) for i in range(len(symbols)) if np.sum(index==i)>1],
        'policy':'Exact original native symbols preferred; otherwise unique native candidate via publisher Ensembl ID; unknown/ambiguous dropped; source columns sharing one symbol summed; no labels'}
    return aligned,vocabulary,coverage


def load_independent_representation(directory, protocol_sha256, sample_ids):
    directory=Path(directory);c=json.loads((directory/'config.json').read_text());d=json.loads((directory/'completed.json').read_text())
    s=json.loads(Path('logs/job-'+d['job_id']+'-status.json').read_text())
    expected={'embeddings.npz','vocabulary.npz','loading.json'}
    if c.get('save_native_inputs'):expected.add('native_inputs.npz')
    if (s['exit_code']!=0 or s['source_commit']!=d['commit'] or c['commit']!=d['commit']
            or sha256_file(directory/'config.json')!=d['config_sha256'] or c['protocol_sha256']!=protocol_sha256
            or set(d['artifacts'])!=expected):
        raise ValueError('Exact successful independent native representation cache required')
    for name,r in d['artifacts'].items():
        p=directory/name
        if p.stat().st_size!=r['size'] or sha256_file(p)!=r['sha256']:raise ValueError('Native representation artifact integrity failed')
    with np.load(directory/'embeddings.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load(directory/'vocabulary.npz',allow_pickle=False) as z:vocabulary={k:z[k] for k in z.files}
    if arrays['cell_ids'].tolist()!=list(sample_ids) or not np.isfinite(arrays['embeddings']).all():
        raise ValueError('Exact independent sample order and finite embeddings required')
    return arrays,vocabulary,c,d
