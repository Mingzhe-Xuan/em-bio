"""Correct selected-cohort responsibilities for fixed component likelihoods."""
from dataclasses import asdict,dataclass
import math
import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class WeightEMSettings:
    max_iterations: int=1000
    weight_tolerance: float=1e-9
    loglik_tolerance: float=1e-10
    monotonic_tolerance: float=1e-10

    def validate(self):
        if type(self.max_iterations) is not int or self.max_iterations<1:raise ValueError('Positive iteration budget required')
        for name in ('weight_tolerance','loglik_tolerance','monotonic_tolerance'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:raise ValueError('Positive finite tolerance required')
        return self


def _weights(value):
    value=np.asarray(value,float)
    if value.ndim!=1 or not len(value) or not np.isfinite(value).all() or np.any(value<0) or not np.isclose(value.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Normalized finite nonnegative mixture weights required')
    return value


def _log_weights(value):
    result=np.full(value.shape,-np.inf);np.log(value,out=result,where=value>0);return result


def population_to_selected_weights(population_weights,selection_probabilities):
    pi=_weights(population_weights);s=np.asarray(selection_probabilities,float)
    if s.shape!=pi.shape or not np.isfinite(s).all() or np.any(s<0) or np.any(s>1):raise ValueError('Aligned selection probabilities required')
    weights=pi*s;total=weights.sum()
    if total<=0:raise ValueError('No component can enter the cohort')
    return weights/total


def selected_responsibilities(log_component_likelihoods,selected_weights):
    L=np.asarray(log_component_likelihoods,float);weights=_weights(selected_weights)
    if L.ndim!=2 or L.shape[0]<1 or L.shape[1]!=len(weights) or np.isnan(L).any() or np.isposinf(L).any():
        raise ValueError('Log component likelihood matrix, allowing zero-support -inf, required')
    joint=L+_log_weights(weights);normalizer=logsumexp(joint,axis=1);unsupported=np.flatnonzero(~np.isfinite(normalizer))
    if len(unsupported):return {'status':'observation_outside_component_support','unsupported_rows':unsupported.tolist(),
        'responsibilities':None,'log_likelihood':None}
    return {'status':'ok_fixed_component_E_step','unsupported_rows':[],
        'responsibilities':np.exp(joint-normalizer[:,None]),'log_likelihood':float(normalizer.sum())}


def fit_selected_weights(log_component_likelihoods,selection_probabilities,*,settings=None,initial_selected_weights=None):
    settings=(settings or WeightEMSettings()).validate();L=np.asarray(log_component_likelihoods,float)
    if L.ndim!=2 or L.shape[0]<1 or L.shape[1]<1:raise ValueError('Nonempty log likelihood matrix required')
    s=np.asarray(selection_probabilities,float)
    if s.shape!=(L.shape[1],) or not np.isfinite(s).all() or np.any(s<0) or np.any(s>1):raise ValueError('Aligned selection probabilities required')
    result={'status':'not_fitted','settings':asdict(settings),'selected_weights':None,
        'population_weights_conditional_on_positive_enrollment_support':None,'log_likelihood_trace':[],
        'offspring_kernels_fixed':True,'capture_and_harvest_treated_as_known':True,'true_branching_rates_estimated':False,
        'unseen_zero_selection_population_mass_identified':False,'method_novelty_established':False}
    result['global_optimum_certified']=False
    if np.any(s==0):
        result.update(status='zero_enrollment_components_not_identifiable',zero_enrollment_components=np.flatnonzero(s==0).tolist());return result
    weights=_weights(initial_selected_weights if initial_selected_weights is not None else np.full(L.shape[1],1/L.shape[1]))
    current=selected_responsibilities(L,weights)
    if current['status']!='ok_fixed_component_E_step':result.update(status=current['status'],unsupported_rows=current['unsupported_rows']);return result
    result['log_likelihood_trace'].append(current['log_likelihood']);result['status']='iteration_budget_exhausted'
    for _ in range(settings.max_iterations):
        next_weights=current['responsibilities'].mean(axis=0);following=selected_responsibilities(L,next_weights)
        if following['status']!='ok_fixed_component_E_step':result['status']=following['status'];break
        before,after=current['log_likelihood'],following['log_likelihood'];result['log_likelihood_trace'].append(after)
        if after<before-settings.monotonic_tolerance*(1+abs(before)):
            result['status']='numerical_monotonicity_failure';break
        converged=(np.max(np.abs(next_weights-weights))<=settings.weight_tolerance and
            abs(after-before)<=settings.loglik_tolerance*(1+abs(before)))
        weights,current=next_weights,following
        if converged:result['status']='ok_fixed_component_weights';break
    result['selected_weights']=weights.tolist()
    log_population=_log_weights(weights)-np.log(s)
    result['population_weights_conditional_on_positive_enrollment_support']=np.exp(log_population-logsumexp(log_population)).tolist()
    result['log_likelihood']=current['log_likelihood']
    scaled=np.exp(L-np.max(L,axis=1,keepdims=True));contrast=scaled[:,1:]-scaled[:,[0]]
    result['empirical_tangent_rank']=int(np.linalg.matrix_rank(contrast)) if contrast.shape[1] else 0
    result['unique_weights_on_observed_likelihoods']=result['empirical_tangent_rank']==L.shape[1]-1
    return result
