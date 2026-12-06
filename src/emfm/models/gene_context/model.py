"""Shared gene context, type-normalized profiles and latent read origins."""
import numpy as np
from scipy.special import logsumexp


class GeneContextMixture:
    def __init__(self,counts,reference,basis,*,prior_precision=1.):
        self.counts,self.reference,self.basis=[np.asarray(x,float) for x in (counts,reference,basis)]
        if (self.counts.ndim!=1 or not np.isfinite(self.counts).all() or np.any(self.counts<0) or self.counts.sum()<=0
                or not np.isfinite(self.counts.sum()) or self.reference.ndim!=2 or self.reference.shape[0]!=len(self.counts)
                or self.reference.shape[1]<1 or not np.isfinite(self.reference).all() or np.any(self.reference<=0)
                or not np.allclose(self.reference.sum(axis=0),1.,rtol=0,atol=1e-10)
                or self.basis.ndim!=2 or self.basis.shape[0]!=len(self.counts) or not np.isfinite(self.basis).all()
                or not np.isfinite(prior_precision) or prior_precision<=0):
            raise ValueError('Aligned counts, positive normalized reference, finite basis and positive prior precision required')
        self.total=float(self.counts.sum());self.q=self.counts/self.total
        self.integer_counts=bool(np.array_equal(self.counts,np.round(self.counts)))
        self.types=self.reference.shape[1];self.rank=self.basis.shape[1]
        self.log_reference=np.log(self.reference);self.penalty=prior_precision/self.total

    def profiles(self,beta):
        beta=np.asarray(beta,float)
        if beta.shape!=(self.rank,) or not np.isfinite(beta).all():raise ValueError('Finite context coefficients required')
        logits=self.log_reference+(self.basis@beta)[:,None]
        normalizer=logsumexp(logits,axis=0)
        return np.exp(logits-normalizer[None,:]),normalizer

    def evaluate(self,theta,beta):
        theta=np.asarray(theta,float);beta=np.asarray(beta,float)
        if theta.shape!=(self.types,) or not np.isfinite(theta).all() or np.any(theta<0) or not np.isclose(theta.sum(),1.,rtol=0,atol=1e-8):
            raise ValueError('Valid normalized RNA-source simplex required')
        profile,_=self.profiles(beta);probability=profile@theta
        if np.any(probability<=0):raise FloatingPointError('Strictly positive observed probabilities required')
        allocation=(self.q/probability)[:,None]*profile*theta[None,:]
        posterior=allocation.sum(axis=0);means=profile.T@self.basis
        score=-float(self.q@np.log(probability));prior=.5*self.penalty*float(beta@beta)
        return {'objective':score+prior,'negative_log_score_per_read':score,'prior_penalty_per_read':prior,
            'allocation':allocation,'profile':profile,'probability':probability,
            'gradient_theta':-profile.T@(self.q/probability),
            'gradient_beta':-self.basis.T@self.q+means.T@posterior+self.penalty*beta}

    def Q(self,beta,allocation):
        allocation=np.asarray(allocation,float)
        if allocation.shape!=self.reference.shape or not np.isfinite(allocation).all() or np.any(allocation<0) or not np.allclose(allocation.sum(axis=1),self.q,rtol=0,atol=1e-10):
            raise ValueError('Complete normalized E-step gene/type allocation required')
        profile,normalizer=self.profiles(beta);weights=allocation.sum(axis=0);means=profile.T@self.basis
        value=float(self.q@(self.basis@beta)-weights@normalizer-.5*self.penalty*(beta@beta))
        gradient=self.basis.T@self.q-means.T@weights-self.penalty*beta
        hessian=self.penalty*np.eye(self.rank)
        for k in range(self.types):
            centered=self.basis-means[k]
            hessian+=weights[k]*(centered.T@(profile[:,k,None]*centered))
        return value,gradient,hessian

    def local_data_rank(self,theta,beta):
        answer=self.evaluate(theta,beta);profile=answer['profile'];means=profile.T@self.basis
        context=np.einsum('gk,k,gkr->gr',profile,theta,self.basis[:,None,:]-means[None,:,:])
        tangent=np.c_[profile[:,:-1]-profile[:,-1,None],context]
        singular=np.linalg.svd(tangent/np.sqrt(answer['probability'])[:,None],compute_uv=False)
        threshold=max(float(np.max(singular,initial=0.))*1e-8,1e-12)
        return {'data_jacobian_rank':int(np.sum(singular>threshold)),'data_parameter_dimension':self.types-1+self.rank,
            'data_jacobian_singular_values':singular,'prior_excluded_from_data_rank':True,'local_rank_is_not_global_identification':True}
