"""Source-only unit weights on the unchanged full or split training records."""
import hashlib
import numpy as np
from emfm.models.source_unit_programs import cluster_evidence_weights


def _enabled(plan):
    policy=plan.get('source_evidence_policy')
    if policy not in (None,'independent_unit_variance_v1'):
        raise ValueError('Unknown source evidence policy')
    return policy is not None


def biological_evidence(case,plan,*,side=None):
    if not _enabled(plan):return None,{'enabled':False}
    if side not in (None,'A','B'):raise ValueError('Original full or A/B training units required')
    units=[[] for _ in case['types']];identities=[[] for _ in units]
    for d,by_type in enumerate(case['source_cells']):
        for k,matrix in enumerate(by_type):
            index=np.arange(matrix.shape[0])
            if side is not None:
                identity=case['dataset']+'|'+case['case_id']+'|source'+str(d)
                derived=int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity+'|'+str(k)).encode()).digest()[:8],'big')
                order=np.random.default_rng(derived).permutation(len(index));mid=len(index)//2
                index=np.sort(order[:mid] if side=='A' else order[mid:])
            units[k].append(matrix[index]);identities[k].append(['source'+str(d)+'/type'+str(k)+'/cell'+str(i) for i in index])
    return cluster_evidence_weights(units,identities,unit_label='independent reference cells; whole query donor excluded')


def native_evidence(task,units,plan,*,split_audit=None,side=None,allow_fractional_counts=False):
    if not _enabled(plan):return None,{'enabled':False}
    if side not in (None,'A','B'):raise ValueError('Original full or A/B training units required')
    if side is not None and (split_audit is None or not split_audit['eligible']):
        raise ValueError('An actual independent library split required')
    data=[];identities=[]
    for k,groups in enumerate(units):
        local=[];ids=[]
        for d,rows in enumerate(groups):
            if side is not None:
                record=next(r for r in split_audit['splits'] if r['type']==k and r['source_position']==d)
                selected=set(str(i) for i in record['library_ids'][side])
                rows=np.asarray([i for i in rows if str(task['ids'][i]) in selected],int)
                if set(str(task['ids'][i]) for i in rows)!=selected:raise ValueError('Exact frozen split identities required')
            if not set(rows).issubset(set(task['reference'])) or set(rows)&(set(task['calibration'])|set(task['evaluation'])):
                raise ValueError('Only original pure reference libraries allowed')
            local.append(task['counts'][rows]);ids.append(task['ids'][rows].tolist())
        data.append(local);identities.append(ids)
    return cluster_evidence_weights(data,identities,unit_label='independent pure RNA libraries (technical, not biological donors)',
                                    allow_fractional_counts=allow_fractional_counts)
