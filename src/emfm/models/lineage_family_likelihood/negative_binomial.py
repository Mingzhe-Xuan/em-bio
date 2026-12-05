"""Conditional count baseline with flexible mean and dispersion, same inputs."""
from dataclasses import asdict,dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma,expit,gammaln
from .model import _observations
from .fit import projected_score


@dataclass(frozen=True)
class NBSettings:
    parameter_bound: float=12.
    minimum_shape: float=.1
    maximum_shape: float=100.
    shape_starts: tuple=(.5,5.)
    max_iterations: int=500
    score_tolerance: float=1e-5

    def validate(self):
        if not np.isfinite([self.parameter_bound,self.minimum_shape,self.maximum_shape,self.score_tolerance]).all() or self.parameter_bound<=0 or not 0<self.minimum_shape<self.maximum_shape or self.score_tolerance<=0:
            raise ValueError('Explicit finite baseline bounds/tolerance required')
        if type(self.max_iterations) is not int or self.max_iterations<1 or not self.shape_starts or any(not self.minimum_shape<s<self.maximum_shape for s in self.shape_starts):raise ValueError('Positive budget/interior starts required')
        return self


def features(early,late,design,model_settings):
    X,Y,D=_observations(early,late,design,model_settings)
    log_x=np.log(X);q=np.asarray(model_settings.early_capture_by_design)[D]
    mean=np.column_stack((np.ones(len(X)),log_x,log_x**2,q,q*log_x))
    shape=np.column_stack((np.ones(len(X)),log_x,q))
    return mean,shape,Y


def log_probabilities(theta,mean_features,shape_features,late,settings):
    eta=mean_features@theta[:5];raw=shape_features@theta[5:];fraction=expit(raw)
    k=settings.minimum_shape+(settings.maximum_shape-settings.minimum_shape)*fraction
    log_k=np.log(k);denominator=np.logaddexp(log_k,eta);y=np.asarray(late)
    log_p=(gammaln(y+k)-gammaln(k)-gammaln(y+1)+k*(log_k-denominator)+y*(eta-denominator))
    return log_p,eta,k,fraction,denominator


def objective(theta,mean_features,shape_features,late,settings):
    log_p,eta,k,fraction,denominator=log_probabilities(theta,mean_features,shape_features,late,settings)
    y=np.asarray(late);mean_score=y*expit(np.log(k)-eta)-k*expit(eta-np.log(k))
    shape_score=digamma(y+k)-digamma(k)+np.log(k)-denominator+1-np.exp(np.log(k+y)-denominator)
    raw_score=shape_score*(settings.maximum_shape-settings.minimum_shape)*fraction*(1-fraction)
    gradient=-np.r_[mean_features.T@mean_score,shape_features.T@raw_score]/len(y)
    return -float(log_p.mean()),gradient


def fit_negative_binomial(early,late,design,model_settings,*,settings=None):
    settings=(settings or NBSettings()).validate();A,B,Y=features(early,late,design,model_settings)
    result={'status':'not_fitted','settings':asdict(settings),'theta':None,'starts':[],'global_optimum_certified':False}
    if not np.any(Y):result['status']='all_late_zero_nonidentification';return result
    bounds=[(-settings.parameter_bound,settings.parameter_bound)]*8
    for shape in settings.shape_starts:
        start=np.zeros(8);start[0]=np.log(Y.mean()+.1)
        fraction=(shape-settings.minimum_shape)/(settings.maximum_shape-settings.minimum_shape)
        start[5]=np.log(fraction/(1-fraction))
        fit=minimize(lambda theta:objective(theta,A,B,Y,settings),start,jac=True,method='L-BFGS-B',bounds=bounds,
            options={'maxiter':settings.max_iterations,'ftol':1e-14,'gtol':settings.score_tolerance*.1,'maxls':40})
        value,gradient=objective(fit.x,A,B,Y,settings);score=projected_score(fit.x,gradient,bounds)
        answer={'status':'ok_conditional_NB' if fit.success and score<=settings.score_tolerance else
            'iteration_budget_exhausted' if fit.nit>=settings.max_iterations else 'score_not_converged',
            'theta':fit.x.tolist(),'log_likelihood':-value*len(Y),'projected_score':score,
            'optimizer_success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit)}
        result['starts'].append(answer)
    result['best_candidate']=max(result['starts'],key=lambda v:v['log_likelihood'])
    valid=[r for r in result['starts'] if r['status']=='ok_conditional_NB']
    if valid:
        best=max(valid,key=lambda r:r['log_likelihood']);result.update(status='ok_conditional_NB',theta=best['theta'],
            log_likelihood=best['log_likelihood'],projected_score=best['projected_score'])
    else:result['status']=result['best_candidate']['status']
    return result
