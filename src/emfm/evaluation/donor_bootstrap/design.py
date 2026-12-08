"""One global original-identity draw per paired biological cohort replicate."""
from math import factorial
import hashlib
import numpy as np


def checked_multiplicity(donors,values):
    names=tuple(donors)
    if len(names)<3 or len(set(names))!=len(names) or any(not isinstance(d,str) or not d for d in names):
        raise ValueError('At least three unique nonempty original donor identities required')
    if set(values)!=set(names) or any(type(values[d]) is not int or values[d]<0 for d in names) or sum(values.values())!=len(names):
        raise ValueError('One nonnegative integer empirical multiplicity per original donor, summing to cohort size, required')
    return tuple(values[d] for d in names)


def design_rows(donors,repeats,seed,minimum_training_donors=2):
    if type(repeats) is not int or repeats<1 or type(seed) is not int or not 1<=minimum_training_donors<len(donors):
        raise ValueError('Explicit finite donor bootstrap budget and reference support rule required')
    checked_multiplicity(donors,{d:1 for d in donors})
    rng=np.random.default_rng(seed);n=len(donors);rows=[]
    for replicate in range(repeats):
        draw=rng.integers(n,size=n);values=np.bincount(draw,minlength=n)
        multiplicity={d:int(values[i]) for i,d in enumerate(donors)}
        distinct=int(np.sum(values>0));eligible=distinct-1>=minimum_training_donors
        rows.append({'replicate':replicate,'drawn_original_donors':[donors[i] for i in draw],
            'multiplicity':multiplicity,'distinct_original_donors':distinct,
            'minimum_distinct_training_donors':distinct-1,'design_qualified':eligible,
            'status':'supported_global_donor_draw' if eligible else 'insufficient_distinct_reference_donors',
            'replicate_copies_are_new_independent_donors':False})
    return rows


def cohort_seed(seed,dataset):
    return int.from_bytes(hashlib.sha256((str(seed)+'|'+dataset+'|global-donor-bootstrap').encode()).digest()[:8],'big')


def exact_support_counts(n,minimum_training_donors=2):
    if type(n) is not int or not 3<=n<=12 or type(minimum_training_donors) is not int or not 1<=minimum_training_donors<n:
        raise ValueError('Finite cohort-size support calculation required')
    row=[0]*(n+1);row[0]=1
    for _ in range(n):row=[0]+[row[k-1]+k*row[k] for k in range(1,n+1)]
    counts={k:row[k]*factorial(n)//factorial(n-k) for k in range(1,n+1)}
    total=n**n;unsupported=sum(value for k,value in counts.items() if k-1<minimum_training_donors)
    if sum(counts.values())!=total:raise AssertionError('Complete ordered identity-draw support required')
    return {'cohort_donors':n,'ordered_draws':total,'draws_by_distinct_donors':counts,
            'unsupported_draws':unsupported,'unsupported_probability':unsupported/total,
            'minimum_distinct_training_donors':minimum_training_donors,
            'assumption':'Uniform empirical sampling of n original donor identities with replacement; query original identity wholly excluded'}


def canonical_partition(labels):
    z=np.asarray(labels)
    if z.ndim!=1 or not len(z) or not np.issubdtype(z.dtype,np.integer) or np.any(z<0):
        raise ValueError('Complete nonnegative hard gene labels required')
    mapping={}
    return tuple(mapping.setdefault(int(x),len(mapping)) for x in z)
