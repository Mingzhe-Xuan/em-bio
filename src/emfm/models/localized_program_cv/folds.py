"""One source-only split balanced for both actual and matched-random groups."""
import numpy as np
from scipy.optimize import linprog


def balanced_folds(source_groups,random_groups,*,seed):
    groups=[np.asarray(value) for value in (source_groups,random_groups)]
    if (groups[0].ndim!=1 or len(groups[0])<2 or groups[1].shape!=groups[0].shape
        or any(not np.issubdtype(g.dtype,np.integer) or not np.array_equal(np.unique(g),np.arange(len(np.unique(g)))) for g in groups)):
        raise ValueError('Aligned contiguous source and random partitions required')
    incidence=np.concatenate([(g[None,:]==np.arange(int(g.max())+1)[:,None]).astype(float) for g in groups],axis=0)
    degrees=incidence.sum(axis=1);lower=np.floor(degrees/2);upper=np.ceil(degrees/2)
    result=linprog(np.random.default_rng(seed).uniform(-1,1,len(groups[0])),A_ub=np.r_[incidence,-incidence],b_ub=np.r_[upper,-lower],bounds=(0,1),method='highs')
    if not result.success:raise RuntimeError('Joint source/control balance flow failed: '+str(result.message))
    assignment=np.rint(result.x).astype(int)
    if np.max(np.abs(result.x-assignment))>1e-7 or np.any(incidence@assignment<lower) or np.any(incidence@assignment>upper) or len(np.unique(assignment))!=2:
        raise RuntimeError('Integral joint balance certificate failed')
    return assignment,{'folds':2,'genes':len(assignment),'fold_sizes':np.bincount(assignment,minlength=2).tolist(),
        'source_groups':[{'group':j,'size':int(np.sum(groups[0]==j)),'fold_counts':np.bincount(assignment[groups[0]==j],minlength=2).tolist()} for j in range(int(groups[0].max())+1)],
        'random_groups':[{'group':j,'size':int(np.sum(g==j)),'fold_counts':np.bincount(assignment[g==j],minlength=2).tolist()} for j in range(int(groups[1].max())+1) for g in groups[1:]],
        'query_counts_used':False,'each_gene_validated_once':True,'integral_bipartite_incidence_solution':True}
