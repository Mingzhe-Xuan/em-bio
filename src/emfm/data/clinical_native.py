"""Label-free native count blocks from the verified original clinical cache."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .download import sha256_file
from .geneformer_embeddings import successful_record
from .clinical_flow import identifier_hash


def clinical_native_blocks(plan_path):
    plan=json.loads(Path(plan_path).read_text());protocol=json.loads(Path(plan['protocol']).read_text())
    parent=Path(plan['input_directory']);config,done=successful_record(parent)
    if (plan['dataset']!='morandini-raw-flow-observables' or sha256_file(plan['protocol'])!=plan['protocol_sha256']
            or config['protocol_sha256']!=plan['protocol_sha256'] or done['config_sha256']!=plan['input_config_sha256']
            or not done['count_cache_replay_verified'] or done['model_prediction_fit_performed']):
        raise ValueError('Exact successful original clinical count cache and label-free native plan required')
    with np.load(parent/'axes.npz',allow_pickle=False) as z:
        keys=('sample_ids','gene_ids','reference_sample_ids','reference_gene_ids','reference_components','component_names')
        axes={k:z[k] for k in keys}
    x=sparse.load_npz(parent/'rna-counts.npz');r=sparse.load_npz(parent/'reference-counts.npz')
    ids=axes['sample_ids'].tolist();reference_ids=axes['reference_sample_ids'].tolist();classes=axes['reference_components']
    names=axes['component_names'].tolist();expected=protocol['expected_counts']
    if (x.shape!=(expected['paired_subjects'],len(axes['gene_ids'])) or r.shape!=(expected['reference_libraries'],len(axes['reference_gene_ids']))
            or identifier_hash(ids)!=protocol['expected_facs_id_sha256'] or len(set(reference_ids))!=len(reference_ids)
            or classes.shape!=(len(reference_ids),) or not np.issubdtype(classes.dtype,np.integer)
            or names!=list(protocol['external_reference']['class_sample_counts'])
            or np.any(classes<0) or np.any(classes>=len(names))
            or {name:int(np.sum(classes==k)) for k,name in enumerate(names)}!=protocol['external_reference']['class_sample_counts']):
        raise ValueError('Exact measured IDs and every original external reference/class required')
    for values in (x,r):
        if not np.isfinite(values.data).all() or np.any(values.data<0) or np.any(values.data!=np.rint(values.data)):
            raise ValueError('Original finite nonnegative integer native input counts required')
    pools=sparse.vstack([sparse.csr_matrix(r[classes==k].sum(axis=0)) for k in range(len(names))],format='csr')
    blocks=[{'name':'morandini','counts':x,'gene_ids':axes['gene_ids'],'sample_ids':ids,'kinds':['measured']*len(ids)},
            {'name':'linsley-individual','counts':r,'gene_ids':axes['reference_gene_ids'],
             'sample_ids':['Linsley::'+s for s in reference_ids],'kinds':['reference-individual']*len(reference_ids)},
            {'name':'linsley-pooled','counts':pools,'gene_ids':axes['reference_gene_ids'],
             'sample_ids':['Linsley::pooled::'+s for s in names],'kinds':['reference-pooled']*len(names)}]
    all_ids=[s for b in blocks for s in b['sample_ids']]
    if len(set(all_ids))!=len(all_ids):raise ValueError('All explicitly namespaced native row IDs must be unique')
    return blocks,{'protocol_sha256':plan['protocol_sha256'],'source_config_sha256':done['config_sha256'],
                   'input_directory':str(parent),'native_input_plan_sha256':sha256_file(plan_path),
                   'scope':plan.get('scope','Label-free native RNA/reference counts only')}


def align_clinical_state_blocks(blocks,mapping,native_symbols):
    from .independent_embedding import align_mixed_native_symbols
    aligned=[];vocabularies={};coverage={}
    for block in blocks:
        counts,vocabulary,record=align_mixed_native_symbols(block['counts'],block['gene_ids'],mapping,native_symbols)
        aligned.append((block,counts,vocabulary['symbols']))
        vocabularies[block['name']]=vocabulary;coverage[block['name']]=record
    symbols=np.asarray(sorted(set().union(*(set(item[2].tolist()) for item in aligned))))
    index={s:i for i,s in enumerate(symbols)};rows=[];ids=[];kinds=[]
    for block,counts,columns in aligned:
        transform=sparse.csr_matrix((np.ones(len(columns),dtype=int),(np.arange(len(columns)),[index[s] for s in columns])),shape=(len(columns),len(symbols)))
        rows.append((counts@transform).tocsr());ids.extend(block['sample_ids']);kinds.extend(block['kinds'])
    if len(set(ids))!=len(ids):raise ValueError('Every native State sample ID must remain unique')
    return sparse.vstack(rows,format='csr'),{'sample_ids':np.asarray(ids),'kinds':np.asarray(kinds),'symbols':symbols},vocabularies,coverage


def reference_feature_spaces(views,native_axes,clinical_axes):
    """Keep raw views and ordinary reference-aware controls, without assay labels."""
    ids=native_axes['sample_ids'].tolist();kinds=native_axes['kinds'].tolist()
    measured=clinical_axes['sample_ids'].tolist();refs=clinical_axes['reference_sample_ids'].tolist()
    components=clinical_axes['reference_components'];names=clinical_axes['component_names'].tolist()
    expected=[*measured,*['Linsley::'+s for s in refs],*['Linsley::pooled::'+s for s in names]]
    if (len(set(ids))!=len(ids) or set(ids)!=set(expected) or len(ids)!=len(expected)
            or len(kinds)!=len(ids) or len(set(expected))!=len(expected)
            or components.shape!=(len(refs),) or set(components.tolist())!=set(range(len(names)))):
        raise ValueError('Every original measured, individual and pooled reference row required')
    by_id={s:i for i,s in enumerate(ids)}
    query=np.asarray([by_id[s] for s in measured]);individual=np.asarray([by_id['Linsley::'+s] for s in refs])
    pooled=np.asarray([by_id['Linsley::pooled::'+s] for s in names])
    if (any(kinds[i]!='measured' for i in query) or any(kinds[i]!='reference-individual' for i in individual)
            or any(kinds[i]!='reference-pooled' for i in pooled) or not views):
        raise ValueError('Exact explicit clinical native row kinds required')
    result={};diagnostics={}
    def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    for name,array in views.items():
        values=np.asarray(array,dtype=float)
        if values.ndim!=2 or values.shape[0]!=len(ids) or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError('Complete finite native feature coordinates required')
        x=values[query];centroids=np.stack([values[individual][components==k].mean(axis=0) for k in range(len(names))])
        reference_cosine=normalize(x)@normalize(centroids).T;pooled_cosine=normalize(x)@normalize(values[pooled]).T
        result[name]=x;result[name+'-reference-centroids']=reference_cosine
        result[name+'-raw-count-pools']=pooled_cosine
        result[name+'-coordinates-and-references']=np.concatenate([x,reference_cosine],axis=1)
        diagnostics[name]={'individual_class_counts':[int(np.sum(components==k)) for k in range(len(names))],
            'zero_norm_measured_rows':int(np.sum(np.linalg.norm(x,axis=1)<1e-12)),
            'zero_norm_centroids':int(np.sum(np.linalg.norm(centroids,axis=1)<1e-12)),
            'scope':'Ordinary cosine reference features, not probabilities or certified cell/read fractions. No assay targets used.'}
    return result,diagnostics
