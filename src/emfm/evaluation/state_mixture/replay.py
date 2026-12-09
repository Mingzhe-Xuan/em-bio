"""Verify that extra controls use the unchanged original mechanism experiment."""
import itertools
import json
from pathlib import Path
import numpy as np

REPLAY_ATOL=1e-10


def _read(folder,name):
    return json.loads((Path(folder)/name).read_text(encoding='utf-8'))


def _array_replay(left,right,name):
    with np.load(Path(left)/name,allow_pickle=False) as a,np.load(Path(right)/name,allow_pickle=False) as b:
        if set(a.files)!=set(b.files):raise ValueError('Original generation array names must remain unchanged')
        for key in a.files:
            if a[key].dtype!=b[key].dtype or not np.array_equal(a[key],b[key]):
                raise ValueError('Original actual generation array changed: '+name+'/'+key)


def _indexed(rows,donor,settings):
    expected=set(itertools.product(settings['scenarios'],settings['strengths'],settings['noise_seeds'],settings['methods']))
    indexed={}
    for row in rows:
        if (row.get('donor')!=donor or row.get('dataset')!='kang' or row.get('query_truth_used_for_inference') is not False
                or type(row.get('qualified')) is not bool or type(row.get('generator_qualified')) is not bool):
            raise ValueError('Same original donor and query-blind RNA task required')
        key=tuple(row[k] for k in ['scenario','strength','noise_seed','method'])
        if key in indexed:raise ValueError('No duplicated mechanism query/method row is allowed')
        indexed[key]=row
    if set(indexed)!=expected:raise ValueError('Every original query and declared method, including failures, is required')
    return indexed


def replay_original_mechanism(originals,extended,original_plan,extended_plan):
    """Read-only integrity comparison; all producer hashes are audited by caller."""
    changed={'version','methods','external_methods','baseline_manifest_sha256','scope'}
    if ({k:v for k,v in original_plan.items() if k not in changed}
            !={k:v for k,v in extended_plan.items() if k not in changed}
            or extended_plan['methods']!=original_plan['methods']+['blend-default-full-rna','blend-emmap-full-rna']
            or extended_plan['external_methods']!=original_plan['external_methods']+['blend-default-full-rna','blend-emmap-full-rna']
            or any(extended_plan['baseline_manifest_sha256'].get(k)!=v for k,v in original_plan['baseline_manifest_sha256'].items())):
        raise ValueError('Only the two predeclared strong controls may extend the original protocol')
    donors=original_plan['donors']
    if set(originals)!=set(donors) or set(extended)!=set(donors) or len(donors)!=len(set(donors)):
        raise ValueError('Every original donor must be present exactly once')
    proofs=[];total_rows=0;total_queries=0;maximum=0.
    for donor in donors:
        old,new=originals[donor],extended[donor]
        for folder in [old,new]:
            if _read(folder,'summary.json')['donor']!=donor:raise ValueError('Producer donor identity changed')
        for name in ['query-counts.npz','generation-arrays.npz']:_array_replay(old,new,name)
        generation=_read(old,'generation.json')
        if generation!=_read(new,'generation.json'):raise ValueError('Original query hashes, truth and state/type quotas must replay exactly')
        audit=_read(old,'input-audit.json')
        if (audit!=_read(new,'input-audit.json') or audit.get('whole_query_donor_excluded') is not True
                or audit.get('response_half_not_used_for_generation') is not True
                or audit.get('learned_programs_not_used_for_generation') is not True
                or not audit.get('independent_cell_split')
                or not all(s.get('disjoint') is True for s in audit['independent_cell_split'])):
            raise ValueError('Original training exclusions and independent cell halves must remain unchanged')
        count=len(original_plan['scenarios'])*len(original_plan['strengths'])*len(original_plan['noise_seeds'])
        if len(generation)!=count:raise ValueError('All original generated queries required')
        left=_indexed(_read(old,'query-results.json'),donor,original_plan)
        right=_indexed(_read(new,'query-results.json'),donor,extended_plan)
        largest=0.
        for key,before in left.items():
            after=right[key]
            ignored={'seconds_new_fit','prediction','MSE'}
            if {k:v for k,v in before.items() if k not in ignored}!={k:v for k,v in after.items() if k not in ignored}:
                raise ValueError('Original query roles, eligibility, failures and RNA coordinates must replay')
            for field in ['prediction','MSE']:
                a,b=before[field],after[field]
                if (a is None)!=(b is None):raise ValueError('Original failed/null and available predictions must be retained')
                if a is None:continue
                a,b=np.asarray(a,float),np.asarray(b,float)
                if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,atol=REPLAY_ATOL,rtol=0):
                    raise ValueError('Original numerical prediction/MSE replay failed: '+donor+'/'+str(key))
                if field=='prediction':largest=max(largest,float(np.max(np.abs(a-b))))
        total_rows+=len(left);total_queries+=count;maximum=max(maximum,largest)
        proofs.append(dict(donor=donor,queries=count,old_method_rows=len(left),maximum_old_prediction_absolute_difference=largest,
                           all_query_arrays_hashes_quotas_and_cell_splits_exact=True,failed_old_rows_preserved=True))
    return dict(original_donors=donors,original_queries=total_queries,original_method_rows=total_rows,
                all_original_query_arrays_and_metadata_exact=True,all_old_method_predictions_replayed=True,
                prediction_replay_atol=REPLAY_ATOL,prediction_replay_rtol=0,
                maximum_old_prediction_absolute_difference=maximum,donor_proofs=proofs,
                no_refits=True,no_successful_subset=True,population_confidence_interval=False)
