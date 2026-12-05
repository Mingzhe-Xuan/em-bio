"""One-state destructive observation and unbounded geometric family output."""
from dataclasses import asdict,dataclass
import math
import numpy as np
from scipy.special import gammaln,logsumexp,xlogy,xlog1py
from scipy.stats import binom


@dataclass(frozen=True)
class FamilyModelSettings:
    initial_counts: tuple=(2,3,4,5,6,7,8)
    early_harvest: float=.5
    early_capture_by_design: tuple=(.4,.6,.8)
    minimum_early_observed: int=2
    selection_model: str='early_enrollment'

    def validate(self):
        if len(self.initial_counts)<1 or len(set(self.initial_counts))!=len(self.initial_counts) or any(type(n) is not int or n<1 or n>128 for n in self.initial_counts):
            raise ValueError('Distinct positive bounded candidate initial counts required')
        if not math.isfinite(self.early_harvest) or not 0<self.early_harvest<1:raise ValueError('Interior harvest required')
        if len(self.early_capture_by_design)<1 or any(not math.isfinite(q) or not 0<q<=1 for q in self.early_capture_by_design):raise ValueError('Positive capture probabilities required')
        if type(self.minimum_early_observed) is not int or self.minimum_early_observed<0:raise ValueError('Nonnegative enrollment threshold required')
        if self.selection_model not in ('early_enrollment','ignore_enrollment_negative_control'):raise ValueError('Unknown selection model')
        return self


def _observations(early,late,design,settings):
    X,Y,D=[np.asarray(a) for a in (early,late,design)]
    if X.ndim!=1 or not len(X) or X.shape!=Y.shape or X.shape!=D.shape:raise ValueError('Aligned nonempty scalar observations/designs required')
    for a in (X,Y,D):
        if not np.isfinite(a).all() or np.any(a<0) or np.any(a!=np.floor(a)) or np.any(a>2**26):raise ValueError('Bounded nonnegative integer observations required')
    if np.any(D>=len(settings.early_capture_by_design)):raise ValueError('Unknown capture design')
    if np.any(X<settings.minimum_early_observed):raise ValueError('Explicit early-only enrollment required; retain late-zero observations')
    return X.astype(np.int64),Y.astype(np.int64),D.astype(np.int64)


class PreparedFamily:
    """Compress repeated observed triples; no initial/regime truth is accepted."""
    def __init__(self,early,late,design,*,settings=None):
        self.settings=(settings or FamilyModelSettings()).validate()
        X,Y,D=_observations(early,late,design,self.settings)
        patterns,self.multiplicity=np.unique(np.column_stack((X,Y,D)),axis=0,return_counts=True)
        self.x,self.y,self.design=patterns.T;self.samples=len(X)
        self.roots=np.asarray(self.settings.initial_counts,int);self.components=len(self.roots)
        self.p0=self.settings.early_harvest*np.asarray(self.settings.early_capture_by_design,float)
        self.retention=(1-self.settings.early_harvest)/(1-self.p0)
        self.log_selection=binom.logsf(self.settings.minimum_early_observed-1,self.roots[None,:],self.p0[:,None])
        if not np.isfinite(self.log_selection).all():raise ValueError('Zero-enrollment root components are not identifiable in this cohort')
        self.design_counts=np.bincount(self.design,weights=self.multiplicity,minlength=len(self.p0))
        potential=self.roots[None,:]-self.x[:,None]
        self.m=np.where(potential>=0,potential,0).astype(float)
        self.early=binom.logpmf(self.x[:,None],self.roots[None,:],self.p0[self.design,None])
        k=np.arange(max(self.roots)+1)[None,None,:]
        m=self.m[:,:,None];y=self.y[:,None,None]
        valid=(potential[:,:,None]>=0)&(((y==0)&(k==0))|((y>0)&(k>=1)&(k<=m)&(k<=y)))
        self.k=np.broadcast_to(np.where(valid,k,0),valid.shape).astype(float)
        self.m_minus_k=np.where(valid,m-k,0).astype(float)
        self.y_minus_k=np.where(valid,y-k,0).astype(float)
        choose_m=gammaln(m+1)-gammaln(self.k+1)-gammaln(np.where(valid,m-k,0)+1)
        safe_y=np.where(y>0,y,1);safe_k=np.where((y>0)&valid,k,1)
        choose_y=gammaln(safe_y)-gammaln(safe_k)-gammaln(np.where((y>0)&valid,y-safe_k+1,1))
        self.coefficient=np.where(valid,choose_m+np.where(y>0,choose_y,0),-np.inf)
        if np.any(~np.isfinite(logsumexp(self.early+logsumexp(self.coefficient,axis=2),axis=1))):
            raise ValueError('Observation outside candidate initial-count support; no clipping or support extension by truth')

    def parameter_vector(self,v,r,log_weights=None):
        eta=np.zeros(self.components-1) if log_weights is None else np.asarray(log_weights,float)
        if eta.shape!=(self.components-1,):raise ValueError('One fixed-reference log weight per nonreference component required')
        return np.r_[float(v),float(r),eta]

    def evaluate(self,theta,*,force_correct_selection=False):
        theta=np.asarray(theta,float)
        if theta.shape!=(self.components+1,) or not np.isfinite(theta).all() or not 0<theta[0]<1 or not 0<theta[1]<1:
            raise ValueError('Interior family probabilities and finite log weights required')
        v,r=theta[:2];eta=np.r_[0.,theta[2:]];log_pi=eta-logsumexp(eta)
        terms=self.log_family_terms(v,r)
        joint=terms+self.early[:,:,None]+log_pi[None,:,None]
        normalizer=logsumexp(joint,axis=(1,2))
        if not np.isfinite(normalizer).all():raise ValueError('Nonfinite observed likelihood')
        posterior=np.exp(joint-normalizer[:,None,None]);root_posterior=posterior.sum(axis=2)
        expected_k=np.sum(posterior*self.k,axis=(1,2));expected_m=np.sum(root_posterior*self.m,axis=1)
        expected_inactive=np.sum(posterior*self.m_minus_k,axis=(1,2))
        expected_excess=np.sum(posterior*self.y_minus_k,axis=(1,2))
        selected_log=logsumexp(self.log_selection+log_pi[None,:],axis=1)
        use_selection=force_correct_selection or self.settings.selection_model=='early_enrollment'
        log_prob=normalizer-selected_log[self.design] if use_selection else normalizer
        return {'log_likelihood':float(self.multiplicity@log_prob),'pattern_log_probabilities':log_prob,
            'root_posterior':root_posterior,'expected_k':expected_k,'expected_m':expected_m,
            'expected_inactive':expected_inactive,'expected_excess':expected_excess,
            'log_population_weights':log_pi,'selected_log':selected_log}

    def log_family_terms(self,v,r):
        if not 0<v<1 or not 0<r<1:raise ValueError('Interior family probabilities required')
        a=self.retention[self.design,None,None]*v
        return (self.coefficient+xlogy(self.k,a)+xlog1py(self.m_minus_k,-a)+
                xlog1py(self.k,-r)+xlogy(self.y_minus_k,r))


def observed_score(prepared,theta):
    answer=prepared.evaluate(theta);v,r=np.asarray(theta)[:2];c=prepared.multiplicity
    K=answer['expected_k'];retention=prepared.retention[prepared.design]
    score_v=float(c@(K/v-answer['expected_inactive']*retention/(1-retention*v)))
    score_r=float(c@(answer['expected_excess']/r-K/(1-r)))
    expected_roots=c@answer['root_posterior']
    if prepared.settings.selection_model=='early_enrollment':
        selected=np.exp(prepared.log_selection+answer['log_population_weights'][None,:]-answer['selected_log'][:,None])
        expected_prior=prepared.design_counts@selected
    else:expected_prior=prepared.samples*np.exp(answer['log_population_weights'])
    return -answer['log_likelihood']/prepared.samples,-np.r_[score_v,score_r,(expected_roots-expected_prior)[1:]]/prepared.samples


def predictive_log_probabilities(prepared,theta):
    """p(late | observed early, design); early enrollment cancels given early."""
    answer=prepared.evaluate(theta,force_correct_selection=True)
    log_pi=answer['log_population_weights']
    early_log=logsumexp(prepared.early+log_pi[None,:],axis=1)
    joint_log=answer['pattern_log_probabilities']+answer['selected_log'][prepared.design]
    return joint_log-early_log


def predictive_from_parameters(prepared,v,r,population_weights):
    """Explicit parameter scoring also permits exact zero-weight reference laws."""
    pi=np.asarray(population_weights,float)
    if pi.shape!=(prepared.components,) or not np.isfinite(pi).all() or np.any(pi<0) or not np.isclose(pi.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Normalized population weights on candidate support required')
    log_pi=np.full(pi.shape,-np.inf);np.log(pi,out=log_pi,where=pi>0)
    component=prepared.early+logsumexp(prepared.log_family_terms(v,r),axis=2)
    return logsumexp(component+log_pi[None,:],axis=1)-logsumexp(prepared.early+log_pi[None,:],axis=1)
