"""One concave-Q Newton ascent per E step: explicitly generalized EM."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from emfm.models.shared_program_deconvolution import ProgramFitSettings,ProgramReference


def _stationarity(answer,theta):
    gradient=answer['gradient_theta']
    context_gradient=answer['gradient_context'];rho=answer['context_coordinates']
    return max(0.,float(gradient@theta-gradient.min()),float(context_gradient@rho-context_gradient.min()))


def _Q_ascent(prepared,beta,allocation,settings):
    value,gradient,negative_hessian=prepared.Q(beta,allocation)
    if np.max(np.abs(gradient),initial=0.)<=settings.root_tolerance:return beta.copy(),'Q_stationary',0.
    direction=np.linalg.lstsq(negative_hessian,gradient,rcond=1e-12)[0]
    if not np.isfinite(direction).all() or float(direction@gradient)<=0:direction=gradient.copy()
    scale=np.max(np.abs(direction),initial=0.)
    if scale>5.:direction*=5./scale
    slope=float(direction@gradient)
    for backtrack in range(40):
        step=2.**(-backtrack);candidate=beta+step*direction
        new_value,_,_=prepared.Q(candidate,allocation)
        if new_value>=value and new_value>=value+1e-4*step*slope-settings.objective_tolerance:
            return candidate,'Q_Newton_ascent',float(new_value-value)
    return beta.copy(),'Q_no_accepted_step',0.


def _direct_objective(prepared,vector,normalize_trial_simplex):
    raw=vector[:prepared.types];beta=vector[prepared.types:]
    if not normalize_trial_simplex:
        result=prepared.evaluate(raw,beta)
        return result['objective'],np.r_[result['gradient_theta'],result['gradient_beta']]
    total=float(raw.sum())
    if not np.isfinite(raw).all() or np.any(raw<0) or not np.isfinite(total) or total<=0:
        raise ValueError('Nonnegative positive-total trial weights required')
    theta=raw/total;result=prepared.evaluate(theta,beta)
    gradient=result['gradient_theta']
    derivative=(gradient-float(gradient@theta))/total
    return result['objective'],np.r_[derivative,result['gradient_beta']]


def fit_rna_sampling_mixture(prepared,*,solver,settings=None,initial_weights=None,initial_context=None,direct_simplex_adapter=False):
    started=perf_counter();settings=settings or ProgramFitSettings()
    mean=prepared.reference.mean(axis=2);settings.validate(ProgramReference(mean,mean))
    if solver not in ('em','direct'):raise ValueError('Explicit em (generalized) or direct solver required')
    theta=np.full(prepared.types,1/prepared.types) if initial_weights is None else np.asarray(initial_weights,float).copy()
    if theta.shape!=(prepared.types,) or not np.isfinite(theta).all() or np.any(theta<=0) or not np.isclose(theta.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError('Strictly positive normalized initial RNA weights required')
    beta=np.zeros(prepared.templates-1)
    if initial_context is not None:
        rho=np.asarray(initial_context,float)
        if rho.shape!=(prepared.templates,) or not np.isfinite(rho).all() or np.any(rho<=0) or not np.isclose(rho.sum(),1.,rtol=0,atol=1e-10):
            raise ValueError('Strictly positive normalized initial context required')
        beta=np.log(rho[:-1])-np.log(rho[-1])
    if type(direct_simplex_adapter) is not bool:raise ValueError('Explicit boolean trial-simplex option required')
    answer=prepared.evaluate(theta,beta);history=[answer['objective']];Q_steps=[];Q_increments=[]
    converged=False;message='iteration_budget_exhausted';iterations=0
    if solver=='em':
        for iterations in range(1,settings.max_iterations+1):
            allocation=answer['allocation'];new_theta=allocation.sum(axis=1);new_theta/=new_theta.sum()
            new_beta,step,increment=_Q_ascent(prepared,beta,allocation,settings)
            updated=prepared.evaluate(new_theta,new_beta)
            if updated['objective']>history[-1]+settings.monotonic_tolerance:raise FloatingPointError('RNA-sampling GEM decreased observed likelihood')
            change=abs(updated['objective']-history[-1]);history.append(updated['objective'])
            theta,beta,answer=new_theta,new_beta,updated;Q_steps.append(step);Q_increments.append(increment)
            if _stationarity(answer,theta)<=settings.score_tolerance and change<=settings.objective_tolerance:
                converged=True;message='stationarity_and_objective_tolerances';break
        evaluations=len(history)
    else:
        def objective(vector):
            return _direct_objective(prepared,vector,direct_simplex_adapter)
        constraint=np.r_[np.ones(prepared.types),np.zeros(prepared.templates-1)]
        result=minimize(objective,np.r_[theta,beta],jac=True,method='SLSQP',bounds=[(0.,1.)]*prepared.types+[(None,None)]*(prepared.templates-1),
            constraints=[{'type':'eq','fun':lambda v:float(constraint@v-1),'jac':lambda v:constraint}],
            options={'ftol':min(settings.objective_tolerance,.01*settings.score_tolerance**2),'maxiter':settings.max_iterations})
        if np.any(result.x[:prepared.types]<-1e-10) or abs(result.x[:prepared.types].sum()-1)>1e-8:raise FloatingPointError('Direct RNA simplex infeasible')
        theta=np.maximum(result.x[:prepared.types],0.);theta/=theta.sum();beta=result.x[prepared.types:]
        answer=prepared.evaluate(theta,beta);history.append(answer['objective'])
        converged=bool(result.success) and _stationarity(answer,theta)<=settings.score_tolerance
        message=str(result.message);iterations=int(result.nit);evaluations=int(result.nfev)
    return {'weights':theta,'context_coordinates':softmax(np.r_[beta,0.]),'context_logits_gauge_fixed':beta,
            'RNA_context_weights':answer['RNA_context_weights'],'joint_weights':answer['joint_weights'],
            'conditional_calibrated_cell_fractions':answer['conditional_calibrated_cell_fractions'],
            'solver':solver,'algorithm':'generalized_EM_one_concave_Q_Newton_ascent' if solver=='em' else 'same_likelihood_direct_SLSQP',
            'converged':converged,'status':'local_stationarity_passed' if converged else 'failed_convergence_gate',
            'message':message,'iterations':iterations,'seconds':perf_counter()-started,'negative_log_score_per_read':answer['objective'],
            'objective_history_per_read':history,'objective_evaluations':evaluations,'Q_step_statuses':Q_steps,'Q_increments':Q_increments,
            'observed_stationarity_gap':_stationarity(answer,theta),'global_optimum_certified':False,
            'direct_simplex_adapter':direct_simplex_adapter,
            'integer_counts_input':prepared.base.integer_counts,
            'objective_kind':'conditional_multinomial' if prepared.base.integer_counts else 'weighted_log_score_not_exact_count_likelihood',
            'unconditional_cell_number_identification':False,'yield_calibration_supplied_externally':True}
