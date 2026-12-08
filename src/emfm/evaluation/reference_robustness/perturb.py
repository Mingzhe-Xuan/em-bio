"""Separate molecule thinning from loss of actual reference donors."""
from dataclasses import replace
import hashlib
import numpy as np


DEPTHS=(1.,.5,.25,.1)
FRACTIONS=(1.,.75,.5)


def stable_seed(*identity):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,identity)).encode()).digest()[:8],'big')


def perturbed_case(case,genes,donors,scenario,level,seed):
    """Return a new inference context, exact eligible cohort and support audit."""
    if (len(genes)!=len(case.observed) or len(set(genes))!=len(genes)
            or set(case.source_donors)!=set(donors)-{case.query_donor}
            or len(set(donors))!=len(donors) or seed<0):
        raise ValueError('Original unique gene/source identities and excluded query required')
    counts=[np.asarray(x) for x in case.source_by_type]
    if any(x.shape!=(len(genes),len(case.source_donors)) or not np.isfinite(x).all()
           or np.any(x<0) or np.any(x!=np.rint(x)) for x in counts):
        raise ValueError('Original integer gene-by-real-donor counts required')
    if scenario=='reference_depth':
        if level not in DEPTHS:raise ValueError('Frozen molecular retention grid required')
        changed=[]
        for kind,x in zip(case.types,counts):
            y=x.copy()
            if level!=1:
                for j,donor in enumerate(case.source_donors):
                    for i,gene in enumerate(genes):
                        rng=np.random.default_rng(stable_seed('reference-depth-v1',seed,case.dataset,case.condition,donor,kind,gene))
                        n=int(x[i,j]);previous=1.
                        for rate in DEPTHS[1:]:
                            n=rng.binomial(n,rate/previous);previous=rate
                            if rate==level:break
                        y[i,j]=n
            changed.append(y)
        retained=list(case.source_donors);index=list(range(len(retained)))
    elif scenario=='reference_units':
        if level not in FRACTIONS:raise ValueError('Frozen actual-donor retention grid required')
        priority=np.random.default_rng(stable_seed('reference-units-v1',seed,case.dataset)).permutation(list(donors)).tolist()
        count=max(2,int(np.ceil(level*len(case.source_donors))))
        chosen={d for d in priority if d!=case.query_donor}
        ordered=[d for d in priority if d in chosen][:count]
        index=[j for j,d in enumerate(case.source_donors) if d in ordered]
        retained=[case.source_donors[j] for j in index];changed=[x[:,index].copy() for x in counts]
    else:raise ValueError('Depth and actual-donor support are separate declared interventions')
    if len(retained)<2:raise ValueError('Two distinct real training donors required')
    empty=[{'type':kind,'donor':retained[j]} for kind,x in zip(case.types,changed) for j in range(len(retained)) if x[:,j].sum()<=0]
    for x in changed:x.setflags(write=False)
    new=replace(case,source_donors=tuple(retained),source_by_type=tuple(changed))
    return new,[d for d in donors if d==case.query_donor or d in retained],{
        'scenario':scenario,'level':level,'seed':seed,'source_donors':retained,'distinct_training_donors':len(retained),
        'reference_type_totals':[x.sum(0).tolist() for x in changed],'empty_type_donor_sources':empty,
        'original_query_unchanged':True,'original_panel_unchanged':True,'molecular_thinning_not_cell_sampling':scenario=='reference_depth',
        'no_empty_source_redraw':True,'whole_query_identity_excluded':case.query_donor not in retained,
        'overlapping_folds_share_original_gene_source_perturbation':True}
