"""Convex proposals with proper likelihood and independently checked LP dual gaps."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize,linprog,brentq


def linear_certificate(prepared,coordinates,*,norm_bound_mode='legacy_two'):
    started=perf_counter();answer=prepared.evaluate(coordinates);gradient=answer['gradient']
    if norm_bound_mode not in ('legacy_two','sharp'):raise ValueError('Explicit audited coordinate norm bound required')
    if norm_bound_mode=='sharp':
        from .certificate import sharp_coordinate_bound
        norm_bound=sharp_coordinate_bound(prepared.bases)['coefficient_norm_bound']
    else:norm_bound=2.
    result=linprog(gradient,A_ub=-prepared.scaled_sparse_constraint,b_ub=np.zeros(prepared.constraint.shape[0]),
        A_eq=prepared.mass[None,:],b_eq=[1.],bounds=[(None,None)]*prepared.dimension,method='highs',
        options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if not result.success:return {'converged':False,'status':'linear_oracle_failed','message':str(result.message),'seconds':perf_counter()-started}
    multiplier=np.maximum(-np.asarray(result.ineqlin.marginals),0.)/prepared.anchor_contributions;mass_dual=float(result.eqlin.marginals[0])
    if not np.isfinite(multiplier).all() or not np.isfinite(mass_dual) or not np.isfinite(result.x).all():
        return {'converged':False,'status':'nonfinite_linear_oracle','seconds':perf_counter()-started}
    residual=gradient-(prepared.constraint.T@multiplier+prepared.mass*mass_dual)
    # Orthonormal blocks and nonnegative unit total mass imply ||coordinates||_2 <= 2.
    # This residual correction makes the dual bound independent of primal LP feasibility.
    residual_norm=float(np.linalg.norm(residual))
    if not np.isfinite(residual_norm):return {'converged':False,'status':'nonfinite_dual_residual','seconds':perf_counter()-started}
    dual_lower=mass_dual-norm_bound*residual_norm;gap=float(gradient@coordinates-dual_lower)
    if gap< -1e-8:raise FloatingPointError('Dual bound exceeds feasible gradient value')
    return {'converged':True,'status':'numerical_LP_dual_bound','gap':max(0.,gap),'dual_mass_multiplier':mass_dual,
        'dual_nonnegative_cone_multipliers':multiplier,'dual_residual_norm':residual_norm,
        'linear_objective_lower_bound':dual_lower,'global_objective_lower_bound':answer['objective']-max(0.,gap),
        'coefficient_norm_bound':norm_bound,'constraint_scaling':'positive_source_anchor','oracle_coordinates':np.asarray(result.x),'oracle_iterations':int(result.nit),
        'message':str(result.message),'seconds':perf_counter()-started}


def fit_affine_cone(prepared,*,initial_joint_weights=None,max_iterations=2000,score_tolerance=1e-6,
                    max_fw_steps=1000,trial_extension_threshold=1e-12,initial_span_coordinates=None,certificate_norm_bound='legacy_two'):
    started=perf_counter()
    if (type(max_iterations) is not int or max_iterations<1 or type(max_fw_steps) is not int or max_fw_steps<0
        or not np.isfinite(score_tolerance) or score_tolerance<=0 or not 0<trial_extension_threshold<1):raise ValueError('Explicit positive numerical controls required')
    if initial_span_coordinates is not None and initial_joint_weights is not None:raise ValueError('Choose one explicit initialization representation')
    b=(prepared.anchor.copy() if initial_joint_weights is None else prepared.from_joint_weights(initial_joint_weights)) if initial_span_coordinates is None else np.asarray(initial_span_coordinates,float).copy()
    b,initial_repair=prepared.repair(b);initial=prepared.evaluate(b);history=[initial['objective']];trials=[];oracle_steps=[];surrogate_extensions=0
    f=prepared.frequency;positive=f>0;threshold=trial_extension_threshold
    def trial_objective(x):
        nonlocal surrogate_extensions
        p=(prepared.design@x)[positive];weight=f[positive];small=p<threshold;surrogate_extensions+=int(np.any(small))
        value=np.empty(len(p));derivative=np.empty(len(p));value[~small]=-np.log(p[~small]);derivative[~small]=-1/p[~small]
        delta=(p[small]-threshold)/threshold
        value[small]=-np.log(threshold)-delta+.5*delta**2;derivative[small]=(-1+delta)/threshold
        return float(weight@value),prepared.design[positive].T@(weight*derivative)
    before=perf_counter()
    result=minimize(trial_objective,b,jac=True,method='SLSQP',constraints=[
        {'type':'eq','fun':lambda x:float(prepared.mass@x-1),'jac':lambda x:prepared.mass},
        {'type':'ineq','fun':lambda x:prepared.constraint@x,'jac':lambda x:prepared.constraint}],
        options={'ftol':1e-14,'maxiter':max_iterations})
    raw_final=np.asarray(result.x);saved_raw=[float(v) if np.isfinite(v) else str(float(v)) for v in raw_final]
    proposal={'optimizer_success':bool(result.success),'message':str(result.message),'iterations':int(result.nit),
        'objective_evaluations':int(result.nfev),'seconds':perf_counter()-before,'surrogate_extension_evaluations':surrogate_extensions,
        'surrogate_is_only_a_trial_extension':True,'accepted':False,'raw_final_coordinates':saved_raw,'raw_final_coordinates_finite':bool(np.isfinite(raw_final).all())}
    try:
        candidate,repair=prepared.repair(result.x);answer=prepared.evaluate(candidate);proposal.update(repair=repair,proper_objective=answer['objective'])
        if answer['objective']<=history[-1]:b=candidate;history.append(answer['objective']);proposal['accepted']=True
    except (ValueError,FloatingPointError) as exc:proposal['rejection']=type(exc).__name__+': '+str(exc)
    trials.append(proposal);certificate=None;stop='convex_gap_budget_exhausted'
    for step in range(max_fw_steps+1):
        certificate=linear_certificate(prepared,b,norm_bound_mode=certificate_norm_bound);small={k:v for k,v in certificate.items() if k not in ['dual_nonnegative_cone_multipliers','oracle_coordinates']};small['step']=step;oracle_steps.append(small)
        if not certificate['converged']:stop=certificate['status'];break
        if certificate['gap']<=score_tolerance:stop='convex_gap_passed';break
        if step==max_fw_steps:break
        try:
            vertex,repair=prepared.repair(certificate['oracle_coordinates']);answer=prepared.evaluate(b);p=answer['probability'][positive];change=(prepared.design@(vertex-b))[positive]
            def derivative(alpha):return -float(f[positive]@(change/(p+alpha*change)))
            if derivative(0)>=0:stop='no_feasible_descent_despite_unmet_gap';break
            alpha=1. if derivative(1)<=0 else float(brentq(derivative,0.,1.,xtol=1e-14,rtol=1e-14))
            candidate=(1-alpha)*b+alpha*vertex;candidate,_=prepared.repair(candidate);updated=prepared.evaluate(candidate)
            if updated['objective']>history[-1]+1e-12:raise FloatingPointError('Proper-likelihood FW update is not monotone')
            oracle_steps[-1].update(step_size=alpha,vertex_repair=repair);b=candidate;history.append(updated['objective'])
        except (ValueError,FloatingPointError,RuntimeError) as exc:stop='FW_step_failed: '+str(exc);break
    final=prepared.evaluate(b);likelihood_pass=bool(certificate and certificate['converged'] and certificate['gap']<=score_tolerance)
    identified=prepared.identification['type_identified'];converged=bool(likelihood_pass and identified and final['minimum_type_gene_contribution']>=0 and final['mass_error']<=1e-10)
    return {'weights':final['weights'],'span_coordinates':b,'type_contributions':final['type_contributions'],
        'negative_log_score_per_read':final['objective'],'initial_objective':initial['objective'],'objective_history_per_read':history,
        'converged':converged,'likelihood_certified':likelihood_pass,'status':'certified_physical_type_identified' if converged else ('type_readout_unidentified' if likelihood_pass and not identified else stop),
        'minimum_type_gene_contribution':final['minimum_type_gene_contribution'],'mass_error':final['mass_error'],
        'global_objective_error_upper_bound_per_read':certificate.get('gap') if certificate else None,'final_linear_certificate':certificate,
        'initial_repair':initial_repair,'optimizer_trials':trials,'linear_oracle_steps':oracle_steps,'identification':prepared.identification,
        'seconds':perf_counter()-started,'fraction_definition':'original post-response panel RNA-source shares','integer_counts_input':prepared.integer_counts_input,
        'novel_optimization_algorithm_claim':False,'probabilities_clipped':False,**prepared.reference_coordinates(b)}
