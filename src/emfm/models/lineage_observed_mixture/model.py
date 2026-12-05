"""Observed-count mixture and exact extra-binomial-thinning forecasts."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class ObservedModelSettings:
    components: int=2
    minimum_early_count: int=2
    minimum_probability: float=1e-5

    def validate(self):
        if type(self.components) is not int or not 1<=self.components<=32:raise ValueError('Positive component count at most32 required')
        if type(self.minimum_early_count) is not int or self.minimum_early_count<1:raise ValueError('Positive early-only threshold required')
        if not np.isfinite(self.minimum_probability) or not 0<self.minimum_probability<.1:raise ValueError('Declared interior shape-probability constraint required')
        return self


def observations(early,late,minimum):
    X,Y=np.asarray(early),np.asarray(late)
    if X.ndim!=1 or not len(X) or X.shape!=Y.shape:raise ValueError('Nonempty aligned observed count vectors required')
    if any(not np.isfinite(a).all() or np.any(a!=np.floor(a)) or np.any(a>2**26) for a in (X,Y)) or np.any(X<minimum) or np.any(Y<0):
        raise ValueError('Observed nonnegative integer counts and early-only enrollment required; no clipping')
    return X.astype(np.int64),Y.astype(np.int64)


def parameters(theta,settings):
    theta=np.asarray(theta,float);k=settings.components;p=k-1;eps=settings.minimum_probability
    if theta.shape!=(4*k-1,) or not np.isfinite(theta).all():raise ValueError('Finite exact parameter vector required')
    b,a,r=np.split(theta[p:],3)
    if any(np.any(v<eps-1e-14) or np.any(v>1-eps+1e-14) for v in (b,a,r)):raise ValueError('Shape probabilities outside declared parameter domain')
    eta=np.r_[0.,theta[:p]];log_w=eta-logsumexp(eta)
    return log_w,b,a,r


def parameter_vector(weights,b,a,r,settings):
    weights=np.asarray(weights,float)
    if weights.shape!=(settings.components,) or not np.isfinite(weights).all() or np.any(weights<=0) or not np.isclose(weights.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Strictly positive normalized component weights required')
    theta=np.r_[np.log(weights[1:])-np.log(weights[0]),b,a,r]
    parameters(theta,settings);return theta


def late_log_components(late,a,r):
    Y=np.asarray(late)[:,None]
    positive=np.log1p(-a)+np.log1p(-r)+(Y-1)*np.log(r)
    return np.where(Y==0,np.log(a),positive)


class PreparedObserved:
    def __init__(self,early,late,*,settings=None):
        self.settings=(settings or ObservedModelSettings()).validate()
        X,Y=observations(early,late,self.settings.minimum_early_count)
        patterns,self.multiplicity=np.unique(np.column_stack((X,Y)),axis=0,return_counts=True)
        self.x,self.y=patterns.T;self.samples=len(X)

    def evaluate(self,theta):
        log_w,b,a,r=parameters(theta,self.settings)
        log_f=np.log1p(-b)+(self.x[:,None]-self.settings.minimum_early_count)*np.log(b)
        log_components=log_w+log_f+late_log_components(self.y,a,r)
        log_probability=logsumexp(log_components,axis=1)
        posterior=np.exp(log_components-log_probability[:,None])
        return log_probability,posterior


def observed_score(prepared,theta):
    log_w,b,a,r=parameters(theta,prepared.settings)
    log_probability,R=prepared.evaluate(theta)
    counts=prepared.multiplicity[:,None]*R/prepared.samples
    nz=counts.sum(axis=0);positive=(prepared.y[:,None]>0)
    b_score=(prepared.x[:,None]-prepared.settings.minimum_early_count)/b-1/(1-b)
    a_score=np.where(positive,-1/(1-a),1/a)
    r_score=np.where(positive,(prepared.y[:,None]-1)/r-1/(1-r),0.)
    gradient=np.r_[(np.exp(log_w)-nz)[1:],-(counts*b_score).sum(axis=0),
        -(counts*a_score).sum(axis=0),-(counts*r_score).sum(axis=0)]
    return -float(prepared.multiplicity@log_probability/prepared.samples),gradient


def predictive(theta,early,late,keep_probability,*,settings=None,mode='transport'):
    settings=(settings or ObservedModelSettings()).validate()
    X,Y=observations(early,late,settings.minimum_early_count)
    s=np.broadcast_to(np.asarray(keep_probability,float),X.shape)
    if not np.isfinite(s).all() or np.any(s<=0) or np.any(s>1):raise ValueError('Known positive retention probabilities at most one required')
    if mode not in ('transport','ignore_retention'):raise ValueError('Explicit forecast transport or shared-fit ablation required')
    if mode=='ignore_retention':s=np.ones(len(X))
    log_w,b,a,r=parameters(theta,settings)
    denominator=np.log1p(-b[None,:]*(1-s[:,None]))
    log_gate=log_w+np.log1p(-b)+(X[:,None]-settings.minimum_early_count)*np.log(b)+X[:,None]*np.log(s[:,None])-(X[:,None]+1)*denominator
    log_gate-=logsumexp(log_gate,axis=1)[:,None];gate=np.exp(log_gate)
    return {'log_probability':logsumexp(log_gate+late_log_components(Y,a,r),axis=1),
        'late_zero_probability':gate@a,'mean':gate@((1-a)/(1-r)),'posterior_components':gate}
