"""Mask-augmented flexible count regression controls with weighted likelihood."""
from dataclasses import asdict,dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma,expit,gammaln
from .model import observations


@dataclass(frozen=True)
class RegressionSettings:
    parameter_bound: float=12.
    minimum_shape: float=.1
    maximum_shape: float=100.
    shape_starts: tuple=(.5,5.)
    max_iterations: int=1000
    score_tolerance: float=1e-5

    def validate(self):
        if not np.isfinite([self.parameter_bound,self.minimum_shape,self.maximum_shape,self.score_tolerance]).all() or self.parameter_bound<=0 or not 0<self.minimum_shape<self.maximum_shape or self.score_tolerance<=0:raise ValueError('Finite parameter/shape bounds and tolerance required')
        if type(self.max_iterations) is not int or self.max_iterations<1 or not self.shape_starts or any(not self.minimum_shape<v<self.maximum_shape for v in self.shape_starts):raise ValueError('Positive budget and declared interior shape starts required')
        return self


def features(early,late,retention,minimum=2):
    X,Y=observations(early,late,minimum);s=np.broadcast_to(np.asarray(retention,float),X.shape)
    if not np.isfinite(s).all() or np.any(s<=0) or np.any(s>1):raise ValueError('Positive retention metadata at most one required')
    x,q=np.log(X),np.log(s)
    return np.column_stack((np.ones(len(X)),x,x*x,q,x*q,q*q)),np.column_stack((np.ones(len(X)),x,q)),Y


def _terms(theta,A,B,Y,kind,settings):
    theta=np.asarray(theta,float)
    if kind=='nb':
        eta=A@theta[:6];raw=B@theta[6:];fraction=expit(raw)
        k=settings.minimum_shape+(settings.maximum_shape-settings.minimum_shape)*fraction
        log_k=np.log(k);denominator=np.logaddexp(log_k,eta)
        lp=gammaln(Y+k)-gammaln(k)-gammaln(Y+1)+k*(log_k-denominator)+Y*(eta-denominator)
        mean_score=Y*expit(log_k-eta)-k*expit(eta-log_k)
        shape_score=digamma(Y+k)-digamma(k)+log_k-denominator+1-np.exp(np.log(k+Y)-denominator)
        derivative=shape_score*(settings.maximum_shape-settings.minimum_shape)*fraction*(1-fraction)
        return lp,mean_score,derivative,k*(log_k-denominator),eta
    if kind=='hurdle_geometric':
        zero_raw,tail_raw=A@theta[:6],A@theta[6:]
        log_a=-np.logaddexp(0,-zero_raw);log_positive=-np.logaddexp(0,zero_raw)
        log_r=-np.logaddexp(0,-tail_raw);log_one_r=-np.logaddexp(0,tail_raw)
        lp=np.where(Y==0,log_a,log_positive+log_one_r+(Y-1)*log_r)
        zero_score=(Y==0)-expit(zero_raw)
        tail_score=np.where(Y>0,(Y-1)-Y*expit(tail_raw),0.)
        return lp,zero_score,tail_score,log_a,log_positive+np.logaddexp(0,tail_raw)
    raise ValueError('Choose NB or hurdle-geometric regression')


def regression_score(theta,A,B,Y,W,kind,settings):
    lp,first,second,_,_=_terms(theta,A,B,Y,kind,settings)
    other=B if kind=='nb' else A
    return -float(W@lp),-np.r_[A.T@(W*first),other.T@(W*second)]


def predictive_regression(theta,early,late,retention,*,kind,settings=None,minimum=2):
    settings=(settings or RegressionSettings()).validate();A,B,Y=features(early,late,retention,minimum)
    lp,_,_,log_zero,log_mean=_terms(theta,A,B,Y,kind,settings)
    return {'log_probability':lp,'late_zero_probability':np.exp(log_zero),'mean':np.exp(log_mean)}


def fit_regression(early,late,retention,weights,*,kind,settings=None,minimum=2):
    settings=(settings or RegressionSettings()).validate();A,B,Y=features(early,late,retention,minimum)
    W=np.asarray(weights,float)
    if W.shape!=Y.shape or not np.isfinite(W).all() or np.any(W<0) or not np.isclose(W.sum(),1.,rtol=0,atol=1e-12):raise ValueError('Aligned normalized declared training weights required')
    result={'status':'not_fitted','kind':kind,'settings':asdict(settings),'theta':None,'starts':[],
        'global_optimum_certified':False,'training_weight_sum':float(W.sum())}
    if not np.any((Y>0)&(W>0)):result['status']='all_late_zero_positive_tail_nonidentified';return result
    mean=float(W@Y);positive=float(W@(Y>0));zero=float(W@(Y==0))
    initial=[]
    if kind=='nb':
        for shape in settings.shape_starts:
            start=np.zeros(9);start[0]=np.log(mean+.1)
            fraction=(shape-settings.minimum_shape)/(settings.maximum_shape-settings.minimum_shape)
            start[6]=np.log(fraction/(1-fraction));initial.append(start)
    elif kind=='hurdle_geometric':
        for scale in (1.,2.):
            start=np.zeros(12);zero_init=np.clip(zero,1e-4,1-1e-4)
            start[0]=np.log(zero_init/(1-zero_init));start[6]=np.log(max(scale*mean/positive-1,.1));initial.append(start)
    else:raise ValueError('Choose NB or hurdle-geometric regression')
    for start in initial:
        start=np.clip(start,-settings.parameter_bound,settings.parameter_bound)
        fit=minimize(lambda theta:regression_score(theta,A,B,Y,W,kind,settings),start,jac=True,method='L-BFGS-B',
            bounds=[(-settings.parameter_bound,settings.parameter_bound)]*len(start),
            options={'maxiter':settings.max_iterations,'ftol':1e-14,'gtol':settings.score_tolerance*.1,'maxls':40})
        value,gradient=regression_score(fit.x,A,B,Y,W,kind,settings);g=np.array(gradient,copy=True)
        g[(fit.x<=-settings.parameter_bound+1e-8)&(g>0)]=0
        g[(fit.x>=settings.parameter_bound-1e-8)&(g<0)]=0;score=float(np.max(np.abs(g)))
        result['starts'].append({'status':'ok_augmented_regression' if fit.success and score<=settings.score_tolerance else
            'iteration_budget_exhausted' if fit.nit>=settings.max_iterations else 'score_not_converged',
            'theta':fit.x.tolist(),'initial_theta':start.tolist(),'weighted_log_likelihood':-value,
            'projected_score':score,'optimizer_success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit)})
    result['best_candidate']=max(result['starts'],key=lambda row:row['weighted_log_likelihood'])
    valid=[row for row in result['starts'] if row['status']=='ok_augmented_regression']
    if valid:
        best=max(valid,key=lambda row:row['weighted_log_likelihood'])
        result.update(status=best['status'],theta=best['theta'],weighted_log_likelihood=best['weighted_log_likelihood'],projected_score=best['projected_score'])
    else:result['status']=result['best_candidate']['status']
    return result
