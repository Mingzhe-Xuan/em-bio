"""Single-condition reference construction; target expression never selects genes."""
import numpy as np
from scipy import sparse
from scipy.special import xlogy


def training_reference(counts,donors,labels,*,held_out,types,identity_genes,minimum_total,pseudocount):
    counts=sparse.csr_matrix(counts);donors,labels=[np.asarray(x).astype(str) for x in (donors,labels)]
    if donors.shape!=labels.shape or donors.shape!=(counts.shape[0],) or str(held_out) not in donors:raise ValueError('Aligned donor/type axes and an existing held-out donor required')
    if len(types)<2 or len(set(types))!=len(types) or type(identity_genes) is not int or identity_genes<1 or type(minimum_total) is not int or minimum_total<1 or not np.isfinite(pseudocount) or pseudocount<=0:raise ValueError('Explicit types, identity budget, count support and positive pseudocount required')
    training=sorted(set(donors)-{str(held_out)})
    if len(training)<2:raise ValueError('At least two independent training donors required')
    aggregate=np.zeros((len(training),counts.shape[1],len(types)));sizes=[]
    for d,donor in enumerate(training):
        size=[]
        for k,label in enumerate(types):
            index=np.flatnonzero((donors==donor)&(labels==label))
            if not len(index):raise ValueError('Every training donor/type requires source cells')
            aggregate[d,:,k]=np.asarray(counts[index].sum(axis=0)).ravel();size.append(len(index))
        sizes.append(size)
    if not np.isfinite(aggregate).all() or np.any(aggregate<0) or np.any(aggregate.sum(axis=1)<=0):raise ValueError('Finite positive training libraries required')
    profiles=aggregate/aggregate.sum(axis=1,keepdims=True);identity=profiles.mean(axis=0);centre=identity.mean(axis=1,keepdims=True)
    score=xlogy(identity,np.divide(identity,centre,out=np.ones_like(identity),where=centre>0)).sum(axis=1)
    eligible=np.flatnonzero(aggregate.sum(axis=(0,2))>=minimum_total)
    if not len(eligible):raise ValueError('No training-supported identity genes')
    genes=np.sort(eligible[np.argsort(-score[eligible],kind='stable')[:identity_genes]])
    selected=aggregate[:,genes,:]+pseudocount;reference=np.transpose(selected/selected.sum(axis=1,keepdims=True),(1,2,0))
    return reference,genes,{'training_donors':training,'held_out_donor':str(held_out),'training_source_cells':sizes,
        'eligible_training_genes':len(eligible),'selected_gene_positions':genes,'selection':'training-only identity Jensen-Shannon contribution; no paired-response score',
        'target_expression_used_for_reference':False,'paired_conditions_invented':False}
