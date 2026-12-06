"""Attach source cells, preserving every frozen panel and reference."""
import hashlib
import numpy as np
from emfm.evaluation.count_context.inputs import prepare_count_cases


def prepare_precision_cases(*args):
    cases=prepare_count_cases(*args);result=[]
    for case in cases:
        if case['dataset']=='kang':matrix,metadata,fields=args[0],args[1],args[2]['metadata_fields']
        else:matrix,metadata,fields=args[5],args[6],{'donor':'donor','condition':'condition','type':'cell_type'}
        donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
        groups=[];audits=[]
        for d,donor in enumerate(case['training_audit']['training_donors']):
            if donor==case['donor']:raise ValueError('Whole query donor excluded from source cells')
            cells=[];type_audits=[]
            for k,label in enumerate(case['types']):
                index=np.flatnonzero((donors==donor)&(conditions==case['condition'])&(labels==label))
                value=matrix[index][:,case['genes']].tocsr()
                if not np.array_equal(np.asarray(value.sum(axis=0)).ravel(),case['training_counts'][d,:,k]):
                    raise ValueError('Source cells must exactly replay frozen training counts')
                cells.append(value)
                type_audits.append({'type':label,'cells':len(index),'original_row_indices_sha256':hashlib.sha256(np.asarray(index,dtype='<i8').tobytes()).hexdigest()})
            groups.append(cells);audits.append({'source_donor':donor,'types':type_audits})
        result.append({**case,'source_cells':groups,'source_cell_audits':audits})
    return result
