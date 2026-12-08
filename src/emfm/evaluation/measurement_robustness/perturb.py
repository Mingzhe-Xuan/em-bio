"""Inference inputs are separate from type-resolved generator/scoring counts."""
from dataclasses import replace
import hashlib
import numpy as np
from emfm.evaluation.reference_robustness.perturb import stable_seed

LEVELS={'query_depth':(1.,.5,.25,.1),
        'random_gene_loss':(1.,.9,.75,.5),
        'marker_gene_loss':(1.,.9,.75,.5)}


def measurement_case(context,genes,query_by_type,scenario,level,seed):
    """Return an unlabeled inference case and the separate actual RNA target."""
    genes=np.asarray(genes);query=np.asarray(query_by_type)
    source=[np.asarray(x) for x in context.source_by_type]
    if (scenario not in LEVELS or level not in LEVELS[scenario] or type(seed) is not int or seed<0
            or genes.shape!=context.observed.shape or len(set(genes.tolist()))!=len(genes)
            or context.query_donor in context.source_donors
            or query.shape!=(len(genes),len(context.types))
            or not np.isfinite(query).all() or np.any(query<0) or np.any(query!=np.rint(query))
            or not np.array_equal(query.sum(axis=1),context.observed)):
        raise ValueError('Exact original gene/type counts and excluded query identity required')
    if any(x.shape!=(len(genes),len(context.source_donors)) or not np.isfinite(x).all()
           or np.any(x<0) or np.any(x!=np.rint(x)) for x in source):
        raise ValueError('Original integer reference gene-by-real-donor axes required')
    keep=np.ones(len(genes),dtype=bool)
    changed=query.astype(np.int64,copy=True)
    if scenario=='query_depth' and level!=1:
        for g,gene in enumerate(genes):
            for k,kind in enumerate(context.types):
                rng=np.random.default_rng(stable_seed('query-depth-v1',seed,context.dataset,
                    context.query_donor,context.condition,kind,gene))
                n=int(query[g,k]);previous=1.
                for rate in LEVELS[scenario][1:]:
                    n=rng.binomial(n,rate/previous);previous=rate
                    if rate==level:break
                changed[g,k]=n
    elif scenario!='query_depth' and level!=1:
        priority=np.array([stable_seed('gene-loss-v1',seed,context.dataset,g) for g in genes],dtype=np.uint64)
        if scenario=='marker_gene_loss':
            pooled=np.column_stack([x.sum(axis=1)+context.pooled_pseudocount for x in source])
            pooled/=pooled.sum(axis=0)
            # Absolute reference contrast ranks strongly expressed type markers.
            score=pooled.max(axis=1)-pooled.min(axis=1)
            remove_order=np.lexsort((priority,-score))
        else:remove_order=np.argsort(priority,kind='stable')
        removed=len(genes)-int(np.ceil(level*len(genes)))
        keep[remove_order[:removed]]=False
        changed=changed[keep]
    y=changed.sum(axis=1)
    new_source=tuple(x[keep].copy() for x in source)
    y.setflags(write=False)
    for x in new_source:x.setflags(write=False)
    new=replace(context,observed=y,source_by_type=new_source)
    totals=changed.sum(axis=0);total=int(totals.sum())
    truth=totals/total if total else None
    audit={'scenario':scenario,'level':level,'seed':seed,
        'original_gene_count':len(genes),'retained_gene_count':int(keep.sum()),
        'retained_gene_positions':genes[keep].tolist(),
        'retained_gene_positions_sha256':hashlib.sha256(np.asarray(genes[keep],dtype='<i8').tobytes()).hexdigest(),
        'original_query_total':int(query.sum()),'retained_query_total':total,
        'retained_query_type_totals':totals.tolist(),
        'target':'actual retained-query measured-panel RNA contribution',
        'target_recomputed_only_in_generator_and_scoring':True,
        'marker_ranking_uses_training_reference_only':scenario=='marker_gene_loss',
        'query_labels_supplied_to_inference':False,'original_full_type_axis_retained':True,
        'whole_query_donor_excluded':True,'zero_query_never_redrawn':True,
        'empty_reference_type_donor_sources':[{'type':kind,'donor':d}
            for kind,x in zip(context.types,new_source) for j,d in enumerate(context.source_donors) if x[:,j].sum()<=0]}
    return new,truth,audit
