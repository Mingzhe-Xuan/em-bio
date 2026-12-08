"""Exact successful biological input producer and query-blind fitting axes."""
from pathlib import Path
import json
import numpy as np
from emfm.evaluation.external_baselines.io import validated_method_run


def load_prepared(directory,status,expected_source,manifest_sha):
    root=Path(directory);done=validated_method_run(root,status,expected_source,manifest_sha)
    index=json.loads((root/'index.json').read_text());summary=json.loads((root/'summary.json').read_text())
    if (summary.get('original_cases')!=20 or summary.get('by_dataset')!={'kang':16,'baron':4}
        or summary.get('real_mixture_training_labels')!=0 or summary.get('evaluation_truth_loaded') is not False
        or not summary.get('original_queries_and_gene_axes_preserved')
        or {d:sum(r['dataset']==d for r in index) for d in ['kang','baron']}!={'kang':16,'baron':4}
        or len({(r['dataset'],r['fold']) for r in index})!=20
        or any(Path(r['directory']).name!=r['directory'] or r['directory'] in ['.','..'] for r in index)):
        raise ValueError('Complete original20-case, zero-mixture-label, query-blind input producer required')
    return index,done


def validate_task(task):
    labels=np.asarray(task['labels']);ids=np.asarray(task['sample_ids']);n=len(ids)
    if (labels.ndim!=2 or labels.shape[0]!=n or labels.shape[1]<2 or len(set(ids.tolist()))!=n
            or task['groups'].shape!=(n,) or task['sample_donors'].shape!=(n,)):
        raise ValueError('Exact complete fitting labels, donors and row axes required')
    roles={}
    for name in ['inner_training','inner_validation','final_training','evaluation']:
        rows=np.asarray(task[name])
        if (rows.ndim!=1 or rows.dtype.kind not in 'iu' or not len(rows) or len(set(rows.tolist()))!=len(rows)
                or rows.min()<0 or rows.max()>=n):raise ValueError('Unique nonempty valid native fitting roles required')
        roles[name]=set(rows.tolist())
    a,b,f,q=[roles[k] for k in ['inner_training','inner_validation','final_training','evaluation']]
    if a&b or a|b!=f or f&q or f|q!=set(range(n)) or len(q)!=1:
        raise ValueError('Disjoint complete original source/query fitting roles required')
    donors=np.asarray(task['sample_donors'])
    if (set(donors[list(a)])&set(donors[list(b)]) or len(set(donors[list(a)]))<2
            or len(set(donors[list(b)]))!=1 or set(donors[list(f)])&set(donors[list(q)])):
        raise ValueError('Whole actual donor holdout required at inner and outer levels')
    if (not np.isfinite(labels[list(f)]).all() or not np.isnan(labels[list(q)]).all()
            or not np.isin(labels[list(f)],[0,1]).all() or not np.all(labels[list(f)].sum(axis=1)==1)):
        raise ValueError('Known pure one-hot source targets and NaN query labels required')
    return task
