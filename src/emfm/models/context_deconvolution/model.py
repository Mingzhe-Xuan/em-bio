"""A common reference coordinate couples cell types within declared groups."""
import numpy as np


class ContextMixture:
    def __init__(self, counts, reference, groups):
        self.counts=np.asarray(counts,float)
        self.reference=np.asarray(reference,float)
        groups=np.asarray(groups)
        if (self.reference.ndim!=3 or min(self.reference.shape)<1
                or self.counts.shape!=(self.reference.shape[0],)
                or not np.isfinite(self.reference).all() or np.any(self.reference<=0)
                or not np.allclose(self.reference.sum(axis=0),1.,rtol=0,atol=1e-10)
                or not np.isfinite(self.counts).all() or np.any(self.counts<0) or not np.isfinite(self.counts.sum()) or self.counts.sum()<=0
                or groups.shape!=(self.reference.shape[1],) or groups.dtype.kind not in 'iu'
                or not np.array_equal(np.unique(groups),np.arange(groups.max()+1))):
            raise ValueError('Positive normalized gene/type/template profiles, observed counts and consecutive integer groups required')
        self.groups=groups.astype(int)
        self.types,self.templates=self.reference.shape[1:]
        self.n_groups=int(groups.max()+1)
        self.relative=self.counts/self.counts.sum()
        self.integer_counts=bool(np.all(self.counts==np.floor(self.counts)))

    def evaluate(self,theta,context):
        theta,context=np.asarray(theta,float),np.asarray(context,float)
        if (theta.shape!=(self.types,) or context.shape!=(self.n_groups,self.templates)
                or not np.isfinite(theta).all() or not np.isfinite(context).all()
                or np.any(theta<0) or np.any(context<0)
                or not np.isclose(theta.sum(),1.,rtol=0,atol=1e-8)
                or not np.allclose(context.sum(axis=1),1.,rtol=0,atol=1e-8)):
            raise ValueError('Composition and group-context simplexes required')
        weights=theta[:,None]*context[self.groups]
        probability=np.einsum('gkd,kd->g',self.reference,weights)
        if np.any(probability<=0):raise FloatingPointError('Positive observable profile required')
        ratio=self.relative/probability
        component_scores=np.einsum('g,gkd->kd',ratio,self.reference)
        theta_gradient=-np.sum(component_scores*context[self.groups],axis=1)
        context_gradient=np.zeros_like(context)
        for k,group in enumerate(self.groups):context_gradient[group]-=theta[k]*component_scores[k]
        return {'objective':-float(self.relative@np.log(probability)),
                'probability':probability,'joint_weights':weights,'component_scores':component_scores,
                'gradient_theta':theta_gradient,'gradient_context':context_gradient}

    def allocation(self,theta,context):
        answer=self.evaluate(theta,context)
        # A[k,d] is expected relative read mass, not donor membership of a patient.
        return answer['joint_weights']*answer['component_scores']


def relative_alignment(reference,shift):
    reference=np.asarray(reference,float)
    if reference.ndim!=3 or type(shift) is not int or not 0<=shift<reference.shape[2]:
        raise ValueError('Gene/type/template reference and bounded integer shift required')
    return np.stack([np.roll(reference[:,k,:],shift*k,axis=1) for k in range(reference.shape[1])],axis=1)
