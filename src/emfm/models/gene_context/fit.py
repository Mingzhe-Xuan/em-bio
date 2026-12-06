"""Exact RNA-fraction update and one concave context-Q Newton ascent."""
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from emfm.models.shared_program_deconvolution import ProgramFitSettings,ProgramReference,PreparedProgramMixture,fit_program_mixture


def stationarity(answer,theta):
    gradient=answer['gradient_theta']
    return max(0.,float(gradient@theta-gradient.min()),float(np.max(np.abs(answer['gradient_beta']),initial=0.)))


def direct_objective(prepared,vector):
    raw,beta=vector[:prepared.types],vector[prepared.types:];total=float(raw.sum())
    if not np.isfinite(raw).all() or np.any(raw<0) or not np.isfinite(total) or total<=0:raise ValueError('Positive-total nonnegative trial weights required')
    theta=raw/total;answer=prepared.evaluate(theta,beta);gradient=answer['gradient_theta']
    return answer['objective'],np.r_[(gradient-gradient@theta)/total,answer['gradient_beta']]


def Q_ascent(prepared,beta,allocation,settings):
    value,gradient,hessian=prepared.Q(beta,allocation)
    if np.max(np.abs(gradient),initial=0.)<=settings.root_tolerance:return beta.copy(),0.
    direction=np.linalg.solve(hessian,gradient)
    if not np.isfinite(direction).all() or gradient@direction<=0:direction=gradient.copy()
    scale=float(np.max(np.abs(direction),initial=0.))
    if scale>5:direction*=5/scale
    for step in 2.**(-np.arange(40)):
        candidate=beta+step*direction;new_value=prepared.Q(candidate,allocation)[0]
        if new_value>=value and new_value>=value+1e-4*step*(gradient@direction)-settings.objective_tolerance:
            return candidate,float(new_value-value)
    return beta.copy(),0.


def fit_gene_context(prepared,*,solver,settings=None,initial_weights=None,initial_coefficients=None):
    started=perf_counter();settings=settings or ProgramFitSettings()
    settings.validate(ProgramReference(prepared.reference,prepared.reference))
    if solver not in ('em','direct'):raise ValueError('Explicit generalized em or direct solver required')
    theta=np.full(prepared.types,1/prepared.types) if initial_weights is None else np.asarray(initial_weights,float).copy()
    beta=np.zeros(prepared.rank) if initial_coefficients is None else np.asarray(initial_coefficients,float).copy()
    if theta.shape!=(prepared.types,) or not np.isfinite(theta).all() or np.any(theta<=0) or not np.isclose(theta.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError('Strictly positive normalized initial RNA-source weights required')
    if beta.shape!=(prepared.rank,) or not np.isfinite(beta).all():raise ValueError('Aligned finite initial context coefficients required')
    if prepared.rank==0:
        result=fit_program_mixture(PreparedProgramMixture(prepared.counts,ProgramReference(prepared.reference,prepared.reference)),
            solver=solver,settings=replace(settings,response_bounds=(0.,0.)),initial_response=0.,initial_weights=None if initial_weights is None else theta)
        return {**result,'context_coefficients':np.empty(0),'context_rank':0,'penalized_objective_per_read':result['negative_log_score_per_read'],
            'prior_penalty_per_read':0.,'zero_context_delegates_original':True,**prepared.local_data_rank(result['weights'],np.empty(0))}
    answer=prepared.evaluate(theta,beta);history=[answer['objective']];increments=[];converged=False;message='iteration_budget_exhausted'
    if solver=='em':
        for iterations in range(1,settings.max_iterations+1):
            allocation=answer['allocation'];new_theta=allocation.sum(axis=0);new_theta/=new_theta.sum()
            new_beta,increment=Q_ascent(prepared,beta,allocation,settings);updated=prepared.evaluate(new_theta,new_beta)
            if updated['objective']>history[-1]+settings.monotonic_tolerance:raise FloatingPointError('Gene-context GEM decreased posterior objective')
            change=abs(updated['objective']-history[-1]);history.append(updated['objective']);increments.append(increment)
            theta,beta,answer=new_theta,new_beta,updated
            if stationarity(answer,theta)<=settings.score_tolerance and change<=settings.objective_tolerance:
                converged=True;message='stationarity_and_objective_tolerances';break
        evaluations=len(history)
    else:
        constraint=np.r_[np.ones(prepared.types),np.zeros(prepared.rank)]
        result=minimize(lambda vector:direct_objective(prepared,vector),np.r_[theta,beta],jac=True,method='SLSQP',
            bounds=[(0.,1.)]*prepared.types+[(None,None)]*prepared.rank,
            constraints=[{'type':'eq','fun':lambda vector:float(constraint@vector-1),'jac':lambda vector:constraint}],
            options={'ftol':min(settings.objective_tolerance,.01*settings.score_tolerance**2),'maxiter':settings.max_iterations})
        if np.any(result.x[:prepared.types]<-1e-10) or abs(result.x[:prepared.types].sum()-1)>1e-8:raise FloatingPointError('Direct final simplex infeasible')
        theta=np.maximum(result.x[:prepared.types],0.);theta/=theta.sum();beta=result.x[prepared.types:]
        answer=prepared.evaluate(theta,beta);history.append(answer['objective']);iterations=int(result.nit);evaluations=int(result.nfev)
        converged=bool(result.success) and stationarity(answer,theta)<=settings.score_tolerance;message=str(result.message)
    return {'weights':theta,'context_coefficients':beta,'context_rank':prepared.rank,'solver':solver,
        'algorithm':'GEM_exact_fraction_and_concave_Q_context_ascent' if solver=='em' else 'same_MAP_direct_SLSQP',
        'converged':converged,'status':'local_stationarity_passed' if converged else 'failed_convergence_gate','message':message,
        'iterations':iterations,'seconds':perf_counter()-started,'negative_log_score_per_read':answer['negative_log_score_per_read'],
        'penalized_objective_per_read':answer['objective'],'prior_penalty_per_read':answer['prior_penalty_per_read'],
        'objective_history_per_read':history,'Q_increments':increments,'objective_evaluations':evaluations,
        'observed_stationarity_gap':stationarity(answer,theta),'global_optimum_certified':False,
        'integer_counts_input':prepared.integer_counts,'objective_kind':'conditional_multinomial_MAP' if prepared.integer_counts else 'weighted_log_score_MAP_not_exact_count_likelihood',
        'weight_interpretation':'Selected-gene RNA-origin fractions after context-dependent type normalization',
        'unconditional_cell_number_identification':False,**prepared.local_data_rank(theta,beta)}
