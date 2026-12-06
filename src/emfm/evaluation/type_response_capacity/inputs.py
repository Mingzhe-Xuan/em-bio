"""Attach raw training counts and target cell groups to replayed original cases."""
import numpy as np
from emfm.evaluation.reference_decomposition.inputs import prepare_cases


def prepare_oracle_cases(kang_counts,kang_meta,baseline,cohort,kang_parent,baron_counts,baron_meta,baron_plan,baron_parent):
    original=prepare_cases(kang_counts,kang_meta,baseline,cohort,kang_parent,baron_counts,baron_meta,baron_plan,baron_parent)
    result=[]
    for case in original:
        if case['dataset']=='kang':
            matrix,metadata=kang_counts,kang_meta;fields=baseline['metadata_fields'];pseudocount=baseline['reference_pseudocount']
        else:
            matrix,metadata=baron_counts,baron_meta;fields={'donor':'donor','condition':'condition','type':'cell_type'};pseudocount=baron_plan['reference_pseudocount']
        donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
        training=[];target=[];source_cells=[]
        for donor in case['training_audit']['training_donors']:
            grouped=[];sizes=[]
            for label in case['types']:
                index=np.flatnonzero((donors==donor)&(conditions==case['condition'])&(labels==label))
                if not len(index):raise ValueError('Original training donor/type support required')
                grouped.append(np.asarray(matrix[index][:,case['genes']].sum(axis=0)).ravel());sizes.append(len(index))
            training.append(np.stack(grouped,axis=1));source_cells.append(sizes)
        for label in case['types']:
            index=np.flatnonzero((donors==case['donor'])&(conditions==case['condition'])&(labels==label))
            target.append(matrix[index][:,case['genes']].tocsr())
        training=np.stack(training);smoothed=training+pseudocount
        reference=np.transpose(smoothed/smoothed.sum(axis=1,keepdims=True),(1,2,0))
        if not np.allclose(reference,case['reference'],rtol=0,atol=1e-14):raise ValueError('Raw aggregate must replay original reference tensor')
        result.append({**{k:case[k] for k in ['dataset','case_id','donor','condition','types','genes','training_audit']},
            'training_counts':training,'target_cells':target,'training_source_cells':source_cells,'original_reference_replayed':True,
            'target_whole_pool_UMIs':int(sum(x.sum() for x in target)),'oracle_target_type_labels_used':True})
    return result
