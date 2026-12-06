"""Internal known RNA origins, without any outer-query observations or truth."""
import numpy as np


def inner_donor_cases(training_counts,training_donors,*,excluded_query_donor,pseudocount):
    counts=np.asarray(training_counts,float);donors=list(training_donors)
    if (counts.ndim!=3 or min(counts.shape)<2 or counts.shape[0]<3 or len(donors)!=len(counts)
        or len(set(donors))!=len(donors) or excluded_query_donor in donors
        or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.rint(counts))
        or not np.isfinite(pseudocount) or pseudocount<=0 or np.any(counts.sum(axis=1)<=0)):
        raise ValueError('Three or more unique training donors, raw gene/type counts, positive pseudocount and whole-query exclusion required')
    cases=[]
    for i,donor in enumerate(donors):
        keep=np.arange(len(donors))!=i;source=counts[keep]+pseudocount
        reference=np.transpose(source/source.sum(axis=1,keepdims=True),(1,2,0))
        observed=counts[i].sum(axis=1);truth=counts[i].sum(axis=0)/observed.sum()
        cases.append({'inner_query_donor':donor,'inner_reference_donors':[d for j,d in enumerate(donors) if keep[j]],
            'observed':observed,'reference':reference,'known_source_RNA_truth':truth,
            'whole_outer_query_excluded':True,'inner_query_excluded_from_reference':True,
            'panel_selected_before_inner_split':True})
    return cases


def select_source_risk(records,candidates,expected_donors,*,tolerance=1e-12):
    candidates=list(candidates);donors=list(expected_donors)
    if (not candidates or len(set(candidates))!=len(candidates) or not donors or len(set(donors))!=len(donors)
        or not np.isfinite(tolerance) or tolerance<0):raise ValueError('Unique complete candidate/donor identities and nonnegative tolerance required')
    lookup={}
    for r in records:
        key=(r['inner_query_donor'],r['candidate'])
        if key in lookup:raise ValueError('Duplicate source risk record')
        lookup[key]=r
    if set(lookup)!={(d,c) for d in donors for c in candidates}:raise ValueError('All frozen source donor/candidate records required')
    invalid=[];risks={}
    for c in candidates:
        values=[]
        for d in donors:
            r=lookup[d,c];value=r['MSE']
            if not r['converged'] or value is None or not np.isfinite(value) or value<0:invalid.append([d,c])
            else:values.append(float(value))
        risks[c]=float(np.mean(values)) if len(values)==len(donors) else None
    if invalid:return {'converged':False,'status':'incomplete_source_candidate_fits','selected':None,'risks':risks,'invalid':invalid}
    best=min(risks.values());selected=next(c for c in candidates if risks[c]<=best+tolerance)
    return {'converged':True,'status':'complete_equal_donor_fraction_risk','selected':selected,'risks':risks,
        'source_donors':len(donors),'outer_query_truth_used':False,'outer_query_expression_used':False}
