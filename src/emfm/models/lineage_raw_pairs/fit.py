import numpy as np
from scipy.optimize import minimize
from .working import PairProblem
from .settings import RawPairSettings


def projected_score(problem,x,gradient):
    score = gradient.copy(); tol = problem.settings.boundary_tolerance
    score[(x-problem.lower <= tol)&(score > 0)] = 0
    score[(problem.upper-x <= tol)&(score < 0)] = 0
    return float(np.max(np.abs(score)))


def describe_candidate(problem,x,nll,status,**details):
    p,D,K = problem.unpack(x)
    return {'status':status,'parameters':x.tolist(),'normalized_negative_working_objective':float(nll),
            'gap_candidate':float(2*np.sqrt(p[0]**2+np.exp(p[1]+p[2]))),
            'observed_basis_generator':[[float(p[0]),float(np.exp(p[1]))],[float(np.exp(p[2])),float(-p[0])]],
            'raw_scale_pair_mean':(K*problem.scale).tolist(),'row_exposure':D.tolist(),**details}


def gem_start(problem,start):
    s = problem.settings; x = problem.initialize(start)
    value,gradient = problem.value_gradient(x)
    trace = [{'iteration':0,'objective':-value,'projected_score':projected_score(problem,x,gradient)}]
    status = 'iteration_budget_exhausted'; evaluations = 1
    for iteration in range(1,s.max_iterations+1):
        z = problem.allocations(x)
        proposal,hits = problem.conditional_K_D(x,z)
        p,D,K = problem.unpack(proposal)
        initial_Q,_ = problem.A_complete_value_gradient(p,z,D,K)
        fit = minimize(lambda q:problem.A_complete_value_gradient(q,z,D,K),p,jac=True,method='L-BFGS-B',
            bounds=list(zip(problem.lower_A,problem.upper_A)),
            options={'maxiter':s.m_step_iterations,'ftol':1e-12,'gtol':s.score_tolerance*.1})
        evaluations += int(fit.nfev)+1
        accepted = bool(np.isfinite(fit.fun) and fit.fun <= initial_Q+s.monotonic_tolerance)
        if accepted: proposal[:3] = fit.x
        next_value,next_gradient = problem.value_gradient(proposal); evaluations += 1
        score = projected_score(problem,proposal,next_gradient)
        trace.append({'iteration':iteration,'objective':-next_value,'projected_score':score,
                      'A_optimizer_status':int(fit.status),'A_optimizer_success':bool(fit.success),
                      'A_proposal_accepted':accepted,'conditional_search_bound_hits':hits})
        if next_value > value+s.monotonic_tolerance:
            return describe_candidate(problem,proposal,next_value,'working_objective_decreased',
                                      trace=trace,evaluations=evaluations,iterations=iteration)
        change = abs(value-next_value);x,value,gradient = proposal,next_value,next_gradient
        if change <= s.objective_tolerance and score <= s.score_tolerance:
            status = 'converged'; break
    return describe_candidate(problem,x,value,status,trace=trace,evaluations=evaluations,iterations=iteration,
                              projected_score=projected_score(problem,x,gradient))


def direct_start(problem,start):
    s=problem.settings;x0=problem.initialize(start)
    fit=minimize(problem.value_gradient,x0,jac=True,method='L-BFGS-B',bounds=list(zip(problem.lower,problem.upper)),
                 options={'maxiter':s.direct_iterations,'ftol':1e-12,'gtol':s.score_tolerance*.1})
    value,gradient=problem.value_gradient(fit.x);score=projected_score(problem,fit.x,gradient)
    status='converged' if fit.success and score<=s.score_tolerance else ('direct_budget_or_solver_failure' if not fit.success else 'score_not_converged')
    return describe_candidate(problem,fit.x,value,status,iterations=int(fit.nit),evaluations=int(fit.nfev)+1,
                              optimizer_status=int(fit.status),optimizer_message=str(fit.message),projected_score=score)


def fit_raw_pairs(G,H,lags,*,optimizer='gem',settings=None):
    if optimizer not in ('gem','direct'):raise ValueError('Unknown optimizer')
    settings=(settings or RawPairSettings()).validate();problem=PairProblem(G,H,lags,settings)
    singular=np.linalg.svd(problem.raw_G,compute_uv=False)
    rank=int(np.sum(singular>settings.rank_tolerance*singular[0])) if singular[0]>0 else 0
    result={'status':'not_fitted','optimizer':optimizer,'settings':settings.to_dict(),'spectral_gap':None,
            'empirical_gram_rank':rank,'pair_normalization':problem.scale,'starts':[],
            'true_joint_count_likelihood':False,'confidence_established':False,
            'global_optimum_certified':False,'full_discrete_moment_realizability_enforced':False,
            'common_absolute_growth_identified':False,'physical_individual_switch_rates_identified':False}
    if rank<2 and settings.rank_policy=='strict_empirical':
        result['status']='empirical_rank_reporting_gate';return result
    if np.any(problem.raw_H.sum(axis=2)==0) or np.any(problem.raw_G.sum(axis=0)==0):
        result['status']='unobserved_pair_type';return result
    for start in settings.starts:
        result['starts'].append((gem_start if optimizer=='gem' else direct_start)(problem,start))
    best=min(result['starts'],key=lambda row:row['normalized_negative_working_objective'])
    result['best_candidate']={key:value for key,value in best.items() if key!='trace'}
    result['best_start_index']=result['starts'].index(best)
    if best['status']!='converged':
        result['status']=best['status'];return result
    x=np.asarray(best['parameters']);tol=settings.boundary_tolerance
    if np.any(x-problem.lower<=tol) or np.any(problem.upper-x<=tol):
        result['status']='parameter_at_search_boundary';return result
    close=[row for row in result['starts'] if row['normalized_negative_working_objective'] <=
           best['normalized_negative_working_objective']+settings.ambiguity_objective_tolerance]
    if np.ptp([row['gap_candidate'] for row in close])>settings.ambiguity_gap_tolerance:
        result['status']='ambiguous_near_equal_fits';return result
    if rank<2:
        result['status']='diagnostic_fit_rank_gate';return result
    result['spectral_gap']=best['gap_candidate'];result['status']='ok_conditional_working_fit'
    return result
