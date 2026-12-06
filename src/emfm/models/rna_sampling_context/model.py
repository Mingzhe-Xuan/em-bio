"""Reference contexts act before type-dependent captured-RNA sampling."""
import numpy as np
from scipy.special import logsumexp
from emfm.models.context_deconvolution import ContextMixture


class RNASamplingMixture:
    def __init__(self,counts,reference,yields):
        reference=np.asarray(reference,float)
        if reference.ndim!=3:raise ValueError('Gene/type/template reference required')
        self.base=ContextMixture(counts,reference,[0]*reference.shape[1])
        self.reference=self.base.reference;self.counts=self.base.counts;self.relative=self.base.relative
        self.types,self.templates=self.base.types,self.base.templates
        self.yields=np.asarray(yields,float)
        if self.yields.shape!=(self.types,self.templates) or not np.isfinite(self.yields).all() or np.any(self.yields<=0):
            raise ValueError('Positive aligned type/template captured-RNA yields required')
        self.log_yields=np.log(self.yields)

    def context(self,beta):
        beta=np.asarray(beta,float)
        if beta.shape!=(self.templates-1,) or not np.isfinite(beta).all():raise ValueError('Finite gauge-fixed template coordinates required')
        logits=np.r_[beta,0.]
        log_normalizer=logsumexp(self.log_yields+logits[None,:],axis=1)
        psi=np.exp(self.log_yields+logits[None,:]-log_normalizer[:,None])
        return psi,log_normalizer-logsumexp(logits)

    def evaluate(self,theta,beta):
        theta=np.asarray(theta,float)
        if theta.shape!=(self.types,) or not np.isfinite(theta).all() or np.any(theta<0) or not np.isclose(theta.sum(),1.,rtol=0,atol=1e-8):
            raise ValueError('Valid RNA-source simplex required')
        psi,log_yield=self.context(beta);joint=theta[:,None]*psi
        probability=np.einsum('gkd,kd->g',self.reference,joint)
        scores=np.einsum('g,gkd->kd',self.relative/probability,self.reference)
        mean=(scores*psi).sum(axis=1)
        gradient_beta=-np.sum(theta[:,None]*psi*(scores-mean[:,None]),axis=0)[:-1]
        gradient_context=-np.sum(theta[:,None]*np.exp(self.log_yields-log_yield[:,None])*(scores-mean[:,None]),axis=0)
        cells=np.zeros_like(theta);positive=theta>0
        cell_logs=np.log(theta[positive])-log_yield[positive]
        cells[positive]=np.exp(cell_logs-logsumexp(cell_logs))
        if not np.isfinite(gradient_context).all():raise FloatingPointError('Finite context-simplex gradient required')
        return {'objective':-float(self.relative@np.log(probability)),'gradient_theta':-mean,'gradient_beta':gradient_beta,
                'gradient_context':gradient_context,'context_coordinates':np.exp(np.r_[beta,0.]-logsumexp(np.r_[beta,0.])),
                'allocation':joint*scores,'joint_weights':joint,'RNA_context_weights':psi,
                'conditional_calibrated_cell_fractions':cells}

    def Q(self,beta,allocation):
        allocation=np.asarray(allocation,float)
        if allocation.shape!=(self.types,self.templates) or not np.isfinite(allocation).all() or np.any(allocation<0) or allocation.sum()<=0:
            raise ValueError('Nonnegative positive-total expected allocation required')
        psi,_=self.context(beta);nk=allocation.sum(axis=1);nd=allocation.sum(axis=0);logits=np.r_[beta,0.]
        value=float(nd@logits-nk@logsumexp(self.log_yields+logits[None,:],axis=1))
        gradient=(nd-nk@psi)[:-1]
        negative_hessian=sum(n*(np.diag(p)-np.outer(p,p)) for n,p in zip(nk,psi))[:-1,:-1]
        return value,gradient,negative_hessian
