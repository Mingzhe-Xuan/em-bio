"""Optional fixed-context convex certificates and observed/Q alternating ascent."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from emfm.models.gene_context.fit import stationarity
from emfm.models.shared_program_deconvolution import ProgramFitSettings,ProgramReference


def _weights(prepared,value):
    value=np.asarray(value,float).copy()
    if value.shape!=(prepared.types,) or not np.isfinite(value).all() or np.any(value<0) or not np.isclose(value.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError('Feasible normalized joint RNA weights required')
    return value


def fixed_profile_objective(profile,q,raw,prior=0.):
    raw=np.asarray(raw,float);total=float(raw.sum())
    if not np.isfinite(raw).all() or np.any(raw<0) or not np.isfinite(total) or total<=0:raise ValueError('Positive-total nonnegative conditional trial required')
    weights=raw/total;probability=profile@weights
    if not np.isfinite(probability).all() or np.any(probability<=0):raise FloatingPointError('Positive conditional profile required')
    gradient=-profile.T@(q/probability)
    value=-float(q@np.log(probability))+prior
    return value,(gradient-float(gradient@weights))/total


def conditional_mixture_step(prepared,beta,weights,*,settings=None):
    started=perf_counter();settings=settings or ProgramFitSettings();weights=_weights(prepared,weights)
    beta=np.asarray(beta,float)
    if beta.shape!=(prepared.rank,) or not np.isfinite(beta).all():raise ValueError('Aligned finite context coefficients required')
    profile,_=prepared.profiles(beta);prior=.5*prepared.penalty*float(beta@beta)
    def evaluate(w):
        probability=profile@w;gradient=-profile.T@(prepared.q/probability)
        value=-float(prepared.q@np.log(probability))+prior
        return value,max(0.,float(gradient@w-gradient.min()))
    initial,initial_gap=evaluate(weights);candidate=weights.copy();success=None;message='initial_convex_gap_certificate';iterations=0;evaluations=0;called=False
    if initial_gap>settings.score_tolerance:
        called=True
        result=minimize(lambda raw:fixed_profile_objective(profile,prepared.q,raw,prior),weights,jac=True,method='SLSQP',
            bounds=[(0.,1.)]*prepared.types,constraints=[{'type':'eq','fun':lambda w:float(w.sum()-1),'jac':lambda w:np.ones(prepared.types)}],
            options={'ftol':min(settings.objective_tolerance,.01*settings.score_tolerance**2),'maxiter':settings.max_iterations})
        success=bool(result.success);message=str(result.message);iterations=int(result.nit);evaluations=int(result.nfev)
        raw=np.asarray(result.x,float)
        if raw.shape!=weights.shape or not np.isfinite(raw).all() or np.any(raw< -1e-10) or abs(raw.sum()-1)>1e-8:raise FloatingPointError('Conditional optimizer returned infeasible final weights')
        candidate=np.maximum(raw,0.);candidate/=candidate.sum()
    candidate_value,candidate_gap=evaluate(candidate);accepted=candidate_value<=initial
    final=candidate if accepted else weights;value,gap=evaluate(final);certified=gap<=settings.score_tolerance
    return {'weights':final,'objective':value,'initial_objective':initial,'initial_gap':initial_gap,'candidate_objective':candidate_value,
        'candidate_gap':candidate_gap,'accepted':accepted,'converged':certified,'composition_frank_wolfe_gap':gap,
        'conditional_objective_lower_bound':value-gap,'conditional_global_objective_error_upper_bound':gap,
        'certificate_is_for_fixed_context_only':True,'optimizer_called':called,'optimizer_success':success,'message':message,
        'iterations':iterations,'objective_evaluations':evaluations,'seconds':perf_counter()-started,
        'certificate_overrides_optimizer_flag_explicitly':bool(certified and success is False)}


def _Q_step(prepared,beta,allocation,settings):
    value,gradient,hessian=prepared.Q(beta,allocation);evaluations=1
    if np.max(np.abs(gradient),initial=0.)<=settings.root_tolerance:return beta.copy(),{'status':'Q_stationary','increment':0.,'Q_evaluations':evaluations}
    direction=np.linalg.solve(hessian,gradient)
    if not np.isfinite(direction).all() or gradient@direction<=0:direction=gradient.copy()
    scale=float(np.max(np.abs(direction),initial=0.))
    if scale>5:direction*=5/scale
    for step in 2.**(-np.arange(40)):
        candidate=beta+step*direction;new=prepared.Q(candidate,allocation)[0];evaluations+=1
        if new>=value and new>=value+1e-4*step*(gradient@direction)-settings.objective_tolerance:
            return candidate,{'status':'concave_Q_Newton_ascent','increment':float(new-value),'Q_evaluations':evaluations}
    return beta.copy(),{'status':'Q_no_accepted_step','increment':0.,'Q_evaluations':evaluations}


def _result(prepared,weights,beta,answer,*,started,algorithm,converged,message,history,inner,Q_steps,extra=None):
    rank=prepared.local_data_rank(weights,beta);marginal=prepared.marginal_linearized_rank(weights,beta)
    result={'weights':prepared.type_fractions(weights),'component_weights':weights,'joint_weights':weights.reshape(prepared.biological_types,prepared.templates),
        'context_coefficients':beta,'context_rank':prepared.rank,'algorithm':algorithm,'solver':'ecme' if prepared.rank else 'strict_convex',
        'converged':bool(converged),'status':'stationarity_passed' if converged else 'failed_convergence_gate','message':message,
        'iterations':len(inner),'seconds':perf_counter()-started,'negative_log_score_per_read':answer['negative_log_score_per_read'],
        'penalized_objective_per_read':answer['objective'],'prior_penalty_per_read':answer['prior_penalty_per_read'],
        'objective_history_per_read':history,'inner_mixture_steps':inner,'context_Q_steps':Q_steps,
        'inner_solver_calls':sum(r.get('optimizer_called',False) for r in inner),'inner_iterations':sum(r.get('iterations') or 0 for r in inner),
        'known_inner_objective_evaluations':sum(r.get('objective_evaluations') or 0 for r in inner),
        'inner_certificate_failures':sum(not r['converged'] for r in inner),'context_Q_evaluations':sum(r.get('Q_evaluations') or 0 for r in Q_steps),
        'unknown_inner_cost_steps':sum(r.get('objective_evaluations') is None for r in inner),
        'unknown_Q_cost_steps':sum(r.get('Q_evaluations') is None for r in Q_steps),
        'observed_stationarity_gap':stationarity(answer,weights),'global_optimum_certified':False,'integer_counts_input':prepared.integer_counts,
        'unconditional_cell_number_identification':False,'reference_templates_are_real_donor_identity':False,
        'weight_interpretation':'Marginal type RNA-source fractions after per-template context normalization',**rank,**marginal}
    return {**result,**(extra or {})}


def fit_strict_free(prepared,*,settings=None):
    started=perf_counter();settings=settings or ProgramFitSettings();settings.validate(ProgramReference(prepared.reference,prepared.reference))
    if prepared.rank!=0:raise ValueError('Strict free baseline requires zero context rank')
    beta=np.empty(0);weights=np.full(prepared.types,1/prepared.types)
    initial=prepared.evaluate(weights,beta)['objective'];inner=conditional_mixture_step(prepared,beta,weights,settings=settings)
    weights=inner['weights'];answer=prepared.evaluate(weights,beta)
    return _result(prepared,weights,beta,answer,started=started,algorithm='strict_convex_free_joint_MLE',converged=inner['converged'],message=inner['message'],
        history=[initial,answer['objective']],inner=[inner],Q_steps=[],extra={'free_family_objective_lower_bound_per_read':inner['conditional_objective_lower_bound'],
            'global_objective_error_upper_bound_per_read':inner['composition_frank_wolfe_gap'],'global_objective_gap_certificate_valid':True})


def fit_template_ecme(prepared,*,settings=None,initial_joint_weights=None):
    started=perf_counter();settings=settings or ProgramFitSettings();settings.validate(ProgramReference(prepared.reference,prepared.reference))
    if prepared.rank==0:return fit_strict_free(prepared,settings=settings)
    weights=_weights(prepared,np.full(prepared.types,1/prepared.types) if initial_joint_weights is None else initial_joint_weights)
    beta=np.zeros(prepared.rank);answer=prepared.evaluate(weights,beta);history=[answer['objective']];inner=[];Q_steps=[];converged=False;message='outer_iteration_budget_exhausted'
    for iteration in range(settings.max_iterations):
        before=perf_counter()
        try:step=conditional_mixture_step(prepared,beta,weights,settings=settings)
        except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
            inner.append({'converged':False,'status':'inner_exception','error':type(error).__name__+': '+str(error),'seconds':perf_counter()-before,'iterations':None,'objective_evaluations':None})
            message='inner_conditional_exception';break
        weights=step['weights'];intermediate=prepared.evaluate(weights,beta)
        if intermediate['objective']>history[-1]+settings.monotonic_tolerance:raise FloatingPointError('Conditional mixture step increased MAP loss')
        step['E_step_component_totals']=intermediate['allocation'].sum(axis=0);inner.append(step)
        try:new_beta,Q_info=_Q_step(prepared,beta,intermediate['allocation'],settings)
        except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
            answer=intermediate;history.append(answer['objective']);message='context_Q_exception'
            Q_steps.append({'status':'Q_exception','error':type(error).__name__+': '+str(error),'Q_evaluations':None});break
        updated=prepared.evaluate(weights,new_beta)
        if updated['objective']>intermediate['objective']+settings.monotonic_tolerance:raise FloatingPointError('Context Q step increased MAP loss')
        change=abs(updated['objective']-history[-1]);history.append(updated['objective']);Q_steps.append(Q_info);beta,answer=new_beta,updated
        if step['converged'] and stationarity(answer,weights)<=settings.score_tolerance and change<=settings.objective_tolerance:
            converged=True;message='final_simplex_context_and_objective_certificates';break
    return _result(prepared,weights,beta,answer,started=started,algorithm='ECME_conditional_observed_ML_then_fresh_E_then_Q_ascent',converged=converged,
        message=message,history=history,inner=inner,Q_steps=Q_steps)
