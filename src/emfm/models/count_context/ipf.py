"""Conditional source-count common effects via pairwise Poisson IPF."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.special import xlogy


@dataclass(frozen=True)
class CountContextSettings:
    max_iterations:int=5000
    margin_tolerance:float=1e-8
    objective_tolerance:float=1e-11
    monotonic_tolerance:float=1e-10

    def validate(self):
        if type(self.max_iterations) is not int or self.max_iterations<1 or any(not np.isfinite(v) or v<=0 for v in [self.margin_tolerance,self.objective_tolerance,self.monotonic_tolerance]):
            raise ValueError('Positive source IPF budget and tolerances required')


def fit_count_context(counts,*,pseudocount,settings=None):
    started=perf_counter();settings=settings or CountContextSettings();settings.validate();raw=np.asarray(counts,float)
    if raw.ndim!=3 or min(raw.shape)<2 or not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw.sum(axis=0)<=0) or not np.isfinite(pseudocount) or pseudocount<=0:
        raise ValueError('Finite nonnegative gene/type/donor counts, positive libraries and pseudocount required')
    n=raw+pseudocount;total=float(n.sum());expected=np.full(n.shape,total/n.size)
    margins=[n.sum(axis=axis,keepdims=True) for axis in (2,1,0)]
    logA=np.full(n.shape[:2],np.log(total/n.size));logB=np.zeros((n.shape[0],n.shape[2]));logC=np.zeros(n.shape[1:])
    def objective(value):return float(np.sum(xlogy(n,n/value)-n+value)/total)
    history=[objective(expected)];minimum_gain=None;converged=False;message='source_iteration_budget_exhausted'
    for iteration in range(1,settings.max_iterations+1):
        for axis,target in zip((2,1,0),margins):
            current=expected.sum(axis=axis,keepdims=True);ratio=target/current
            gain=float(np.sum(xlogy(target,ratio)-target+current)/total)
            if gain< -settings.monotonic_tolerance:raise FloatingPointError('IPF marginal projection has negative analytic improvement')
            minimum_gain=gain if minimum_gain is None else min(minimum_gain,gain)
            expected*=ratio
            if axis==2:logA+=np.log(ratio[:,:,0])
            elif axis==1:logB+=np.log(ratio[:,0,:])
            else:logC+=np.log(ratio[0,:,:])
        if not np.isfinite(expected).all() or np.any(expected<=0):raise FloatingPointError('Positive finite fitted source means required')
        value=objective(expected)
        if value>history[-1]+settings.monotonic_tolerance:raise FloatingPointError('Source IPF increased Poisson divergence')
        change=abs(value-history[-1]);history.append(value)
        errors=[float(np.max(np.abs(expected.sum(axis=axis,keepdims=True)-target)/target)) for axis,target in zip((2,1,0),margins)]
        if max(errors)<=settings.margin_tolerance and change<=settings.objective_tolerance:
            converged=True;message='all_three_pairwise_margins_and_objective_stable';break
    reconstruction=np.exp(logA[:,:,None]+logB[:,None,:]+logC[None,:,:])
    reconstruction_error=float(np.max(np.abs(reconstruction-expected)/expected))
    if reconstruction_error>1e-8:raise FloatingPointError('Source log-linear factor reconstruction failed')
    common=logB-logB.mean(axis=1,keepdims=True);common-=common.mean(axis=0,keepdims=True)
    probability=expected/expected.sum(axis=0,keepdims=True)
    score=max(float(np.max(np.abs(expected.sum(axis=axis,keepdims=True)-target)))/total for axis,target in zip((2,1,0),margins))
    return {'converged':converged,'status':'source_margin_stationarity_passed' if converged else 'source_failed_convergence_gate','message':message,
        'iterations':iteration,'seconds':perf_counter()-started,'raw_UMIs':float(raw.sum()),'smoothed_count_total':total,'pseudocount':pseudocount,
        'common_log_gene_effect':common,'expected_counts':expected,'type_donor_probabilities':probability,'log_gene_type_factor':logA,
        'log_gene_donor_factor':logB,'log_type_donor_exposure':logC,'objective_history_per_read':history,'poisson_I_divergence_per_read':history[-1],
        'conditional_negative_log_score_per_read':-float(np.sum(n*np.log(probability))/total),'relative_pairwise_margin_errors':errors,
        'maximum_pairwise_score_per_read':score,'log_factor_reconstruction_max_relative_error':reconstruction_error,
        'minimum_analytic_substep_improvement_per_read':minimum_gain,'pairwise_projection_steps':3*iteration,
        'integer_counts_input':bool(np.all(raw==np.floor(raw))),'no_finite_global_objective_error_bound_claimed':True,
        'target_expression_used':False,'cell_number_calibration':False,'existing_IPF_framework_not_original_algorithm':True}
