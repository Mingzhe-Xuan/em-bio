import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse


def assemble(dataset, fold, source_blocks, source_groups, genes, components,
             queries, query_ids, calibration_labels, evaluation_truth, evaluation_groups,
             *, pseudocount, source_unit, target):
    k=len(components);source=[];types=[];groups=[]
    if len(source_blocks)!=k or len(source_groups)!=k:
        raise ValueError('Explicit actual source blocks for every original type required')
    for type_index,(blocks,names) in enumerate(zip(source_blocks,source_groups)):
        if len(blocks)!=len(names):raise ValueError('Actual source names must match blocks')
        for block,name in zip(blocks,names):
            block=sparse.csr_matrix(block)
            if block.shape[0]<1 or block.shape[1]!=len(genes):
                raise ValueError('Nonempty original source measurement axes required')
            source.append(block);types.extend([type_index]*block.shape[0])
            groups.extend([str(name)]*block.shape[0])
    x=sparse.vstack(source,format='csr');q=np.asarray(queries,float)
    labels=np.asarray(calibration_labels,float).reshape(-1,k);truth=np.asarray(evaluation_truth,float).reshape(-1,k)
    if (q.shape!=(len(query_ids),len(genes)) or len(q)!=len(labels)+len(truth)
            or len(evaluation_groups)!=len(truth) or len(set(query_ids))!=len(query_ids)
            or not np.isfinite(x.data).all() or np.any(x.data<0)
            or not np.isfinite(q).all() or np.any(q<0) or np.any(q.sum(axis=1)<=0)
            or not np.isfinite(labels).all() or not np.isfinite(truth).all()
            or not np.allclose(truth.sum(axis=1),1) or np.any(truth<0)
            or (len(labels) and (not np.allclose(labels.sum(axis=1),1) or np.any(labels<0)))
            or pseudocount<=0):
        raise ValueError('Unchanged complete query, source and target axes required')
    types=np.asarray(types,int)
    pooled=np.column_stack([np.asarray(x[types==j].sum(axis=0)).ravel()+pseudocount for j in range(k)])
    pooled/=pooled.sum(axis=0)
    return {'dataset':dataset,'fold':fold,'source_counts':x,'source_types':types,'source_groups':np.asarray(groups),
            'gene_ids':np.asarray(genes,str),'components':list(components),'queries':q,
            'query_ids':list(query_ids),'calibration_labels':labels,'evaluation_truth':truth,
            'evaluation_groups':np.asarray(evaluation_groups,str),'pooled_profile':pooled,
            'source_unit':source_unit,'target':target,'pseudocount':pseudocount}


def biological_folds(cases, genes_by_dataset, pseudocounts):
    result=[]
    for c in cases:
        blocks=[[c['source_cells'][d][k] for d in range(len(c['source_cells']))] for k in range(len(c['types']))]
        names=[list(c['training_audit']['training_donors']) for _ in c['types']]
        if c['donor'] in {s for row in names for s in row}:raise ValueError('Whole query donor must remain held out')
        g=np.asarray(genes_by_dataset[c['dataset']],str)[c['genes']]
        one=assemble(c['dataset'],c['case_id'],blocks,names,g,c['types'],c['observed'][None],
                     [c['case_id']],[],c['truth'][None],[c['case_id']],pseudocount=pseudocounts[c['dataset']],
                     source_unit='Observed reference cells, grouped by real training donor at the same condition',
                     target='Observed original selected-panel RNA/UMI source fractions')
        one['original_case_audit']={'donor':c['donor'],'condition':c['condition'],'source_donors':names[0],
                                    'gene_positions_sha256':hashlib.sha256(np.asarray(c['genes'],dtype='<i8').tobytes()).hexdigest()}
        result.append(one)
    if len(result)!=20 or sum(f['dataset']=='kang' for f in result)!=16 or sum(f['dataset']=='baron' for f in result)!=4:
        raise ValueError('All original 16+4 biological pools required')
    return result


def native_folds(tasks,dataset,metadata,groups_by_source=None):
    result=[]
    for task in tasks:
        k=task['labels'].shape[1];blocks=[];names=[]
        for j in range(k):
            rows=np.asarray([r for r in task['reference'] if task['pure'][r]==j])
            if groups_by_source is None:
                blocks.append([task['counts'][r] for r in rows]);names.append([str(task['ids'][r]) for r in rows])
            else:
                values=np.asarray(groups_by_source[task['source']])
                order=sorted(set(values[rows]));blocks.append([task['counts'][rows[values[rows]==s]] for s in order]);names.append(order)
        cal,query=task['calibration'],task['evaluation'];rows=np.r_[cal,query]
        if set(task['reference'])&(set(cal)|set(query)) or set(cal)&set(query):
            raise ValueError('Original native pure/calibration/evaluation roles must remain disjoint')
        result.append(assemble(dataset,task['fold'],blocks,names,task['genes'],[str(j) for j in range(k)],
            task['counts'][rows].toarray(),task['ids'][rows].tolist(),task['labels'][cal],task['labels'][query],
            task['groups'][query],pseudocount=metadata['pseudocount'],
            source_unit='Technical pure RNA/expression libraries; not fabricated individual reference cells or biological donors',
            target=metadata['target']))
    if len(result)!={'cellbench':8,'gse220605':6}[dataset]:raise ValueError('All original native folds required')
    return result


def save_folds(folds,output):
    output=Path(output);index=[]
    for number,fold in enumerate(folds):
        name=fold['dataset']+'_'+str(number);folder=output/name;folder.mkdir()
        sparse.save_npz(folder/'source-counts.npz',fold['source_counts'])
        np.savez_compressed(folder/'input.npz',source_types=fold['source_types'],source_groups=fold['source_groups'],
            gene_ids=fold['gene_ids'],queries=fold['queries'],calibration_labels=fold['calibration_labels'],
            pooled_profile=fold['pooled_profile'])
        np.savez_compressed(folder/'evaluation.npz',truth=fold['evaluation_truth'],groups=fold['evaluation_groups'])
        record={key:fold[key] for key in ['dataset','fold','components','query_ids','source_unit','target','pseudocount']}
        record.update(directory=name,calibration_rows=len(fold['calibration_labels']),evaluation_rows=len(fold['evaluation_truth']),
                      source_measurements=fold['source_counts'].shape[0],genes=len(fold['gene_ids']))
        if 'original_case_audit' in fold:record['original_case_audit']=fold['original_case_audit']
        (folder/'axes.json').write_text(json.dumps(record,indent=2));index.append(record)
    (output/'folds.json').write_text(json.dumps(index,indent=2))
    return index
