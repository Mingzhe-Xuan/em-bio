"""Closed-form EM and identical-likelihood direct optimization controls."""
from dataclasses import asdict,dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from .model import observed_score,parameter_vector,parameters


@dataclass(frozen=True)
class ObservedFitSettings:
    start_seeds: tuple=(101,202,303)
    max_iterations: int=1500
    score_tolerance: float=1e-5
    loglik_tolerance: float=1e-10
    monotonic_tolerance: float=1e-9
    empty_positive_policy: str='retain_previous_and_flag'

    def validate(self):
        if type(self.max_iterations) is not int or self.max_iterations<1 or not self.start_seeds or any(type(seed) is not int or seed<0 for seed in self.start_seeds):raise ValueError('Explicit positive budget and fixed start seeds required')
        if not np.isfinite([self.score_tolerance,self.loglik_tolerance,self.monotonic_tolerance]).all() or min(self.score_tolerance,self.loglik_tolerance,self.monotonic_tolerance)<=0:raise ValueError('Finite positive convergence thresholds required')
        if self.empty_positive_policy not in ('retain_previous_and_flag','fail_start'):raise ValueError('Declared empty-positive-component policy required')
        return self


def initial_parameters(prepared,seeds):
    k=prepared.settings.components;c=prepared.multiplicity;n=prepared.samples
    excess=float(c@(prepared.x-prepared.settings.minimum_early_count))/n
    zero=float(c@(prepared.y==0))/n;positive=c@(prepared.y>0)
    positive_mean=float(c@prepared.y)/positive if positive else 1.
    center=np.array([excess/(1+excess),zero,(positive_mean-1)/positive_mean])
    eps=prepared.settings.minimum_probability;center=np.clip(center,10*eps,1-10*eps)
    starts=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);spread=np.linspace(-1.,1.,k) if k>1 else np.zeros(1)
        b,a,r=[np.clip(expit(logit(v)+spread+rng.normal(0,.6,k)),eps,1-eps) for v in center]
        weights=rng.dirichlet(np.ones(k))
        starts.append(parameter_vector(weights,b,a,r,prepared.settings))
    return starts


def projected_score(theta,gradient,model):
    answer=np.array(gradient,copy=True);p=model.components-1;eps=model.minimum_probability
    for i in range(p,len(theta)):
        if theta[i]<=eps+1e-10 and answer[i]>0:answer[i]=0
        if theta[i]>=1-eps-1e-10 and answer[i]<0:answer[i]=0
    return float(np.max(np.abs(answer)))


def _em_start(prepared,start,settings):
    theta=np.array(start,copy=True);value,gradient=observed_score(prepared,theta)
    trace=[];status='iteration_budget_exhausted';initial=-value*prepared.samples
    eps=prepared.settings.minimum_probability;m=prepared.settings.minimum_early_count
    for iteration in range(settings.max_iterations):
        _,R=prepared.evaluate(theta);counts=R*prepared.multiplicity[:,None]
        nz=counts.sum(axis=0);positive=counts[prepared.y>0].sum(axis=0)
        if np.any(nz<=0):status='numerical_component_collapse';break
        excess=counts.T@(prepared.x-m);zero=counts[prepared.y==0].sum(axis=0)
        late_excess=counts[prepared.y>0].T@(prepared.y[prepared.y>0]-1)
        unidentified=np.flatnonzero(positive==0)
        if len(unidentified) and settings.empty_positive_policy=='fail_start':status='component_positive_tail_nonidentified';break
        old_r=parameters(theta,prepared.settings)[3]
        r=np.array(old_r,copy=True);active=positive>0
        r[active]=late_excess[active]/(positive[active]+late_excess[active])
        following=parameter_vector(nz/nz.sum(),np.clip(excess/(nz+excess),eps,1-eps),
            np.clip(zero/nz,eps,1-eps),np.clip(r,eps,1-eps),prepared.settings)
        new_value,new_gradient=observed_score(prepared,following)
        score=projected_score(following,new_gradient,prepared.settings)
        trace.append({'iteration':iteration+1,'log_likelihood':-new_value*prepared.samples,
            'projected_score':score,'theta':following.tolist(),'retained_unidentified_tail_components':unidentified.tolist()})
        if new_value>value+settings.monotonic_tolerance*(1+abs(value)):
            status='numerical_monotonicity_failure';break
        delta=abs(value-new_value);theta,value,gradient=following,new_value,new_gradient
        if score<=settings.score_tolerance and delta<=settings.loglik_tolerance*(1+abs(value)):
            status='ok_observed_mixture';break
    return {'status':status,'theta':theta.tolist(),'log_likelihood':-value*prepared.samples,
        'projected_score':projected_score(theta,gradient,prepared.settings),
        'initial_log_likelihood':initial,'iterations':len(trace),'trace':trace}


def fit_mixture(prepared,*,optimizer='em',settings=None,starts=None):
    settings=(settings or ObservedFitSettings()).validate()
    if optimizer not in ('em','direct'):raise ValueError('Choose EM or same-objective direct')
    starts=initial_parameters(prepared,settings.start_seeds) if starts is None else starts
    if len(starts)!=len(settings.start_seeds):raise ValueError('One shared initial parameter vector per fixed seed required')
    for start in starts:parameters(start,prepared.settings)
    result={'status':'not_fitted','optimizer':optimizer,'settings':asdict(settings),'model_settings':asdict(prepared.settings),
        'theta':None,'starts':[],'global_optimum_certified':False,'physical_process_identified':False}
    p=prepared.settings.components-1;eps=prepared.settings.minimum_probability
    bounds=[(None,None)]*p+[(eps,1-eps)]*(3*prepared.settings.components)
    for seed,start in zip(settings.start_seeds,starts):
        if optimizer=='em':answer=_em_start(prepared,start,settings)
        else:
            fit=minimize(lambda theta:observed_score(prepared,theta),start,jac=True,method='L-BFGS-B',bounds=bounds,
                options={'maxiter':settings.max_iterations,'ftol':1e-14,'gtol':settings.score_tolerance*.1,'maxls':40})
            value,gradient=observed_score(prepared,fit.x);score=projected_score(fit.x,gradient,prepared.settings)
            answer={'status':'ok_observed_mixture' if fit.success and score<=settings.score_tolerance else
                'iteration_budget_exhausted' if fit.nit>=settings.max_iterations else 'score_not_converged',
                'theta':fit.x.tolist(),'log_likelihood':-value*prepared.samples,'projected_score':score,
                'optimizer_success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit),'trace':[]}
        answer.update(seed=seed,initial_theta=np.asarray(start).tolist());result['starts'].append(answer)
    best=max(result['starts'],key=lambda row:row['log_likelihood'])
    result['best_candidate']={key:value for key,value in best.items() if key!='trace'}
    valid=[row for row in result['starts'] if row['status']=='ok_observed_mixture']
    if valid:
        best=max(valid,key=lambda row:row['log_likelihood'])
        result.update(status='ok_observed_mixture',theta=best['theta'],log_likelihood=best['log_likelihood'],projected_score=best['projected_score'])
    else:result['status']=best['status']
    return result
