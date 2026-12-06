"""Add training source counts while preserving all original bulk cases."""
import numpy as np
from emfm.evaluation.reference_decomposition.inputs import prepare_cases


def prepare_count_cases(kang_counts,kang_meta,baseline,cohort,kang_parent,baron_counts,baron_meta,baron_plan,baron_parent):
    cases=prepare_cases(kang_counts,kang_meta,baseline,cohort,kang_parent,baron_counts,baron_meta,baron_plan,baron_parent)
    result=[]
    for case in cases:
        matrix,metadata,fields,pseudo=(kang_counts,kang_meta,baseline['metadata_fields'],baseline['reference_pseudocount']) if case['dataset']=='kang' else (baron_counts,baron_meta,{'donor':'donor','condition':'condition','type':'cell_type'},baron_plan['reference_pseudocount'])
        donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
        training=[]
        for donor in case['training_audit']['training_donors']:
            if donor==case['donor']:raise ValueError('Whole held-out donor must not enter training source counts')
            grouped=[]
            for label in case['types']:
                index=np.flatnonzero((donors==donor)&(conditions==case['condition'])&(labels==label))
                if not len(index):raise ValueError('Every training donor/type needs observed source cells')
                grouped.append(np.asarray(matrix[index][:,case['genes']].sum(axis=0)).ravel())
            training.append(np.stack(grouped,axis=1))
        training=np.stack(training);smoothed=training+pseudo;reference=np.transpose(smoothed/smoothed.sum(axis=1,keepdims=True),(1,2,0))
        if not np.allclose(reference,case['reference'],rtol=0,atol=1e-14):raise ValueError('Training source counts must replay original raw reference')
        result.append({**case,'training_counts':training,'training_counts_replay_original_reference':True})
    return result
