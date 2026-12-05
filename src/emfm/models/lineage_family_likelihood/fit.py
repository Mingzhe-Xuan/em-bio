"""Selection-corrected EM blocks and the identical observed-likelihood control."""
from dataclasses import asdict,dataclass
import math
import numpy as np
from scipy.optimize import brentq,minimize
from scipy.special import logsumexp
from .model import observed_score


@dataclass(frozen=True)
class FamilyFitSettings:
    starts: tuple=((.3,.2),(.7,.5))
    minimum_probability: float=1e-6
    log_weight_bound: float=12.
    max_iterations: int=500
    mstep_max_iterations: int=100
    score_tolerance: float=1e-5
    loglik_tolerance: float=1e-10
    monotonic_tolerance: float=1e-9

    def validate(self):
        if not 0<self.minimum_probability<.5 or not math.isfinite(self.log_weight_bound) or self.log_weight_bound<=0:raise ValueError('Explicit finite parameter bounds required')
        for key in ('max_iterations','mstep_max_iterations'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:raise ValueError('Positive optimizer budgets required')
        for key in ('score_tolerance','loglik_tolerance','monotonic_tolerance'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<=0:raise ValueError('Positive finite tolerance required')
        if not self.starts or any(len(v)!=2 or any(not self.minimum_probability<p<1-self.minimum_probability for p in v) for v in self.starts):raise ValueError('Interior fixed initial values required')
        return self


def projected_score(theta,gradient,bounds):
    gradient=np.array(gradient,copy=True)
    for i,(lower,upper) in enumerate(bounds):
        if theta[i]<=lower+1e-8 and gradient[i]>0:gradient[i]=0
        if theta[i]>=upper-1e-8 and gradient[i]<0:gradient[i]=0
    return float(np.max(np.abs(gradient)))


def _weight_mstep(prepared,expected_roots,theta,settings):
    if prepared.components==1:return np.zeros(0),{'success':True,'iterations':0}
    conditional=prepared.settings.selection_model=='early_enrollment'
    def objective(eta_free):
        eta=np.r_[0.,eta_free]
        if conditional:
            denominator=logsumexp(prepared.log_selection+eta[None,:],axis=1)
            value=prepared.design_counts@denominator-expected_roots@eta
            probability=np.exp(prepared.log_selection+eta[None,:]-denominator[:,None])
            gradient=prepared.design_counts@probability-expected_roots
        else:
            value=prepared.samples*logsumexp(eta)-expected_roots@eta
            gradient=prepared.samples*np.exp(eta-logsumexp(eta))-expected_roots
        return value/prepared.samples,gradient[1:]/prepared.samples
    result=minimize(objective,theta[2:],jac=True,method='L-BFGS-B',bounds=[(-settings.log_weight_bound,settings.log_weight_bound)]*(prepared.components-1),
        options={'maxiter':settings.mstep_max_iterations,'ftol':1e-14,'gtol':settings.score_tolerance*.1,'maxls':30})
    before=objective(theta[2:])[0];after=objective(result.x)[0]
    if after>before+settings.monotonic_tolerance:raise ValueError('Weight M-step increased its negative complete objective')
    return result.x,{'success':bool(result.success),'iterations':int(result.nit),'negative_Q_before':float(before),'negative_Q_after':float(after)}


def _em_start(prepared,start,settings,bounds):
    theta=np.array(start,copy=True);value,gradient=observed_score(prepared,theta);trace=[];status='iteration_budget_exhausted'
    initial_log_likelihood=-value*prepared.samples
    for step in range(settings.max_iterations):
        answer=prepared.evaluate(theta);c=prepared.multiplicity;K=answer['expected_k']
        total_k=float(c@K);total_y=float(c@prepared.y);retention=prepared.retention[prepared.design]
        def v_score(v):return float(c@(K/v-answer['expected_inactive']*retention/(1-retention*v)))
        lower,upper=bounds[0]
        next_v=lower if v_score(lower)<=0 else upper if v_score(upper)>=0 else brentq(v_score,lower,upper,xtol=1e-13)
        next_r=float(np.clip(float(c@answer['expected_excess'])/total_y,*bounds[1]))
        eta,weight_info=_weight_mstep(prepared,c@answer['root_posterior'],theta,settings)
        following=np.r_[next_v,next_r,eta];new_value,new_gradient=observed_score(prepared,following)
        trace.append({'iteration':step+1,'log_likelihood':-new_value*prepared.samples,'v':float(next_v),'r':float(next_r),
            'projected_score':projected_score(following,new_gradient,bounds),'log_weight_parameters':eta.tolist(),'weight_mstep':weight_info})
        if new_value>value+settings.monotonic_tolerance*(1+abs(value)):
            status='numerical_monotonicity_failure';break
        delta=abs(value-new_value);theta,value,gradient=following,new_value,new_gradient
        if projected_score(theta,gradient,bounds)<=settings.score_tolerance and delta<=settings.loglik_tolerance*(1+abs(value)):
            status='ok_observed_likelihood';break
    return {'status':status,'theta':theta.tolist(),'log_likelihood':-value*prepared.samples,'initial_log_likelihood':initial_log_likelihood,
        'projected_score':projected_score(theta,gradient,bounds),'trace':trace}


def fit_family(prepared,*,optimizer='em',settings=None):
    settings=(settings or FamilyFitSettings()).validate()
    if optimizer not in ('em','direct'):raise ValueError('Choose EM or identical observed-likelihood direct control')
    result={'status':'not_fitted','optimizer':optimizer,'settings':asdict(settings),'model_settings':asdict(prepared.settings),
        'theta':None,'starts':[],'global_optimum_certified':False,'physical_birth_death_rates_identified':False,
        'capture_and_harvest_treated_as_known':True,'unseen_zero_enrollment_mass_identified':False}
    if not np.any(prepared.y):result['status']='all_late_zero_nonidentification';return result
    p=settings.minimum_probability
    bounds=[(p,1-p),(p,1-p)]+[(-settings.log_weight_bound,settings.log_weight_bound)]*(prepared.components-1)
    for initial in settings.starts:
        start=prepared.parameter_vector(*initial)
        if optimizer=='em':answer=_em_start(prepared,start,settings,bounds)
        else:
            fit=minimize(lambda theta:observed_score(prepared,theta),start,jac=True,method='L-BFGS-B',bounds=bounds,
                options={'maxiter':settings.max_iterations,'ftol':1e-14,'gtol':settings.score_tolerance*.1,'maxls':40})
            value,gradient=observed_score(prepared,fit.x);score=projected_score(fit.x,gradient,bounds)
            answer={'status':'ok_observed_likelihood' if fit.success and score<=settings.score_tolerance else
                'iteration_budget_exhausted' if fit.nit>=settings.max_iterations else 'score_not_converged',
                'theta':fit.x.tolist(),'log_likelihood':-value*prepared.samples,'projected_score':score,
                'optimizer_success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit),'trace':[]}
        result['starts'].append(answer)
    best=max(result['starts'],key=lambda a:a['log_likelihood']);result['best_candidate']={k:v for k,v in best.items() if k!='trace'}
    valid=[answer for answer in result['starts'] if answer['status']=='ok_observed_likelihood']
    if valid:
        best=max(valid,key=lambda a:a['log_likelihood']);theta=np.array(best['theta']);eta=np.r_[0.,theta[2:]]
        result.update(status='ok_observed_likelihood',theta=theta.tolist(),log_likelihood=best['log_likelihood'],
            projected_score=best['projected_score'],population_weights_within_candidate_support=np.exp(eta-logsumexp(eta)).tolist(),
            family_probabilities_at_bound=bool(np.any(theta[:2]<=p+1e-8)|np.any(theta[:2]>=1-p-1e-8)),
            weight_log_parameters_at_bound=int(np.count_nonzero(np.abs(theta[2:])>=settings.log_weight_bound-1e-8)))
    else:result['status']=best['status']
    return result
