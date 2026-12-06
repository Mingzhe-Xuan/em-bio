"""Exact source-allocation EM and an independently parameterized direct control."""
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from emfm.models.shared_program_deconvolution import ProgramReference,PreparedProgramMixture,ProgramFitSettings,fit_program_mixture


def _gap(answer,theta,context):
    first=answer['gradient_theta'];second=answer['gradient_context']
    return max(0.,float(first@theta-first.min()),
               *[float(gradient@weights-gradient.min()) for gradient,weights in zip(second,context)])


def fit_context_mixture(prepared,*,solver,settings=None):
    started=perf_counter();settings=settings or ProgramFitSettings()
    settings.validate(ProgramReference(prepared.reference.mean(axis=2),prepared.reference.mean(axis=2)))
    if solver not in ('em','direct'):raise ValueError('Explicit em or direct solver required')
    theta=np.full(prepared.types,1/prepared.types)
    context=np.full((prepared.n_groups,prepared.templates),1/prepared.templates)
    answer=prepared.evaluate(theta,context);history=[answer['objective']]
    converged=False;message='iteration_budget_exhausted';iterations=0
    if solver=='em':
        for iterations in range(1,settings.max_iterations+1):
            allocation=prepared.allocation(theta,context)
            updated_theta=allocation.sum(axis=1);updated_theta/=updated_theta.sum()
            updated_context=context.copy()
            for group in range(prepared.n_groups):
                value=allocation[prepared.groups==group].sum(axis=0)
                if value.sum()>0:updated_context[group]=value/value.sum()
            updated=prepared.evaluate(updated_theta,updated_context)
            if updated['objective']>history[-1]+settings.monotonic_tolerance:
                raise FloatingPointError('Exact coupled-context EM decreased observed likelihood')
            change=abs(updated['objective']-history[-1]);history.append(updated['objective'])
            theta,context,answer=updated_theta,updated_context,updated
            if _gap(answer,theta,context)<=settings.score_tolerance and change<=settings.objective_tolerance:
                converged=True;message='stationarity_and_objective_tolerances';break
        evaluations=len(history)
    else:
        size=prepared.types+context.size
        constraint=np.zeros((prepared.n_groups+1,size));constraint[0,:prepared.types]=1
        for group in range(prepared.n_groups):
            start=prepared.types+group*prepared.templates
            constraint[group+1,start:start+prepared.templates]=1
        def objective(vector):
            result=prepared.evaluate(vector[:prepared.types],vector[prepared.types:].reshape(context.shape))
            return result['objective'],np.r_[result['gradient_theta'],result['gradient_context'].ravel()]
        result=minimize(objective,np.r_[theta,context.ravel()],jac=True,method='SLSQP',bounds=[(0.,1.)]*size,
            constraints=[{'type':'eq','fun':lambda v:constraint@v-1.,'jac':lambda v:constraint}],
            options={'ftol':settings.objective_tolerance,'maxiter':settings.max_iterations})
        vector=result.x
        if np.any(vector < -1e-10) or np.max(np.abs(constraint@vector-1.))>1e-8:
            raise FloatingPointError('Direct coupled fit returned infeasible simplexes')
        theta=np.maximum(vector[:prepared.types],0.);theta/=theta.sum()
        context=np.maximum(vector[prepared.types:].reshape(context.shape),0.);context/=context.sum(axis=1,keepdims=True)
        answer=prepared.evaluate(theta,context);history.append(answer['objective'])
        converged=bool(result.success) and _gap(answer,theta,context)<=settings.score_tolerance
        message=str(result.message);iterations=int(result.nit);evaluations=int(result.nfev)
    return {'weights':theta,'context_weights':context,'joint_weights':answer['joint_weights'],
            'solver':solver,'converged':converged,'status':'local_stationarity_passed' if converged else 'failed_convergence_gate',
            'message':message,'iterations':iterations,'seconds':perf_counter()-started,
            'negative_log_score_per_read':answer['objective'],'objective_history_per_read':history,
            'objective_evaluations':evaluations,'simplex_stationarity_gap':_gap(answer,theta,context),
            'integer_counts_input':prepared.integer_counts,'global_optimum_certified':False,
            'cell_number_proportions_identified':False,'reference_coordinates_are_real_donor_identity':False}


def fit_flat_reference(prepared,*,solver,settings=None):
    reference=prepared.reference.reshape(prepared.reference.shape[0],-1)
    flat=PreparedProgramMixture(prepared.counts,ProgramReference(reference,reference))
    fit=fit_program_mixture(flat,solver=solver,settings=replace(settings or ProgramFitSettings(),response_bounds=(0.,0.)),initial_response=0.)
    joint=fit['weights'].reshape(prepared.types,prepared.templates)
    theta=joint.sum(axis=1)
    # A convex supporting hyperplane bounds the enlarged free-joint family from below.
    # This remains a valid lower bound without declaring the free fit converged.
    answer=flat.evaluate(fit['weights'],0.)
    gradient=answer['gradient_weights']
    gap=max(0.,float(gradient@fit['weights']-gradient.min()))
    return {**fit,'flat_weights':fit['weights'],'weights':theta,'joint_weights':joint,
            'free_family_objective_lower_bound_per_read':fit['negative_log_score_per_read']-gap}
