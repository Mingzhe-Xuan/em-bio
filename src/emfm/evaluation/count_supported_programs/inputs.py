"""Actual source counts and disjoint independent source measurements."""
import hashlib
import numpy as np
from emfm.models.type_response_capacity import split_cells


def biological_source_halves(case, *, seed):
    groups = case['source_cells']; halves = {'A':[], 'B':[]}; audit = []
    for d, cells in enumerate(groups):
        split, record = split_cells(cells, case_id=case['dataset']+'|'+case['case_id']+'|source'+str(d), seed=seed)
        for side in halves: halves[side].append(split[side])
        audit.append({'source_position':d, 'types':record})
    raw = np.asarray(case['training_counts'])
    if not np.array_equal(np.stack(halves['A'])+np.stack(halves['B']), raw):
        raise ValueError('Disjoint cells must exactly replay original training counts')
    return {side:[np.column_stack([row[:,k] for row in values]) for k in range(raw.shape[2])]
            for side,values in halves.items()}, {'eligible':True, 'unit':'independent reference cells',
            'query_cells_used':False, 'disjoint_full_coverage':True, 'splits':audit}


def native_source_counts(task, reference_audit):
    ids = [str(x) for x in task['ids']]
    if len(set(ids)) != len(ids): raise ValueError('Unique original library identities required')
    lookup = {name:i for i,name in enumerate(ids)}
    counts = []; groups = reference_audit['actual_groups_by_type']; units = []
    for k, names in enumerate(groups):
        columns = []; rows_by_group = []
        for group in names:
            item = next(a for a in reference_audit['source_libraries'] if a['type']==k and a['group']==group)
            rows = np.array([lookup[str(name)] for name in item['source_ids']], int)
            if (len(set(rows)) != len(rows) or not set(rows).issubset(set(task['reference']))
                    or set(rows)&(set(task['calibration'])|set(task['evaluation'])) or np.any(task['pure'][rows]!=k)):
                raise ValueError('Only actual pure reference libraries may define source evidence')
            columns.append(np.asarray(task['counts'][rows].sum(axis=0)).ravel()); rows_by_group.append(rows)
        counts.append(np.column_stack(columns)); units.append(rows_by_group)
    return counts, units


def native_source_halves(task, units, *, identity, seed):
    if any(len(rows)<2 for by_type in units for rows in by_type):
        return None, {'eligible':False, 'reason':'at least one actual type/source has fewer than two independent pure RNA libraries',
                       'no_read_thinning_or_fabricated_replicates':True}
    halves = {'A':[], 'B':[]}; audit = []
    for k, by_group in enumerate(units):
        columns = {'A':[], 'B':[]}
        for d, rows in enumerate(by_group):
            derived = int.from_bytes(hashlib.sha256((str(seed)+'|'+identity+'|'+str(k)+'|'+str(d)).encode()).digest()[:8], 'big')
            order = np.random.default_rng(derived).permutation(rows); mid = len(order)//2
            selected = {'A':order[:mid], 'B':order[mid:]}
            audit.append({'type':k, 'source_position':d, 'library_ids':{s:task['ids'][v].tolist() for s,v in selected.items()},
                          'disjoint_full_coverage':True})
            for side, index in selected.items(): columns[side].append(np.asarray(task['counts'][index].sum(axis=0)).ravel())
        for side in halves: halves[side].append(np.column_stack(columns[side]))
    return halves, {'eligible':True, 'unit':'independent pure RNA libraries (technical, not biological donors)',
                     'no_read_thinning_or_fabricated_replicates':True, 'splits':audit}


def source_reference(counts, smoothing, *, group_names=None):
    columns=[]
    for k, x in enumerate(counts):
        # Preserve the original per-source vector arithmetic. Matrix-axis
        # reductions can change fixed signatures for fractional, wide-range RNA.
        normalized=[]
        for d in range(x.shape[1]):
            raw=np.asarray(x[:,d])+smoothing[k]
            normalized.append(raw/raw.sum())
        columns.append(np.column_stack(normalized))
    width=max(p.shape[1] for p in columns)
    padded=[np.column_stack([p,np.repeat(p[:,:1],width-p.shape[1],axis=1)]) for p in columns]
    reference=np.stack(padded,axis=1)
    if group_names is None:
        common=reference if all(p.shape[1]==width for p in columns) else reference[:,:,:0]
    else:
        names=sorted(set.intersection(*(set(n) for n in group_names)))
        common=np.stack([np.column_stack([p[:,group_names[k].index(n)] for n in names]) if names else np.empty((len(p),0))
                         for k,p in enumerate(columns)],axis=1)
    return reference,common
