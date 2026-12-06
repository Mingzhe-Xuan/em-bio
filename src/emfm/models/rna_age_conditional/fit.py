"""Latent-type EM with an optional conditional likelihood M-step."""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from .likelihood import validate_inputs,likelihood,information


def conditional_Q(beta,assigned,total,phi):
    """Normalized complete conditional Q, gradient, Hessian; last beta is zero."""
    full=np.r_[beta,0.];logits=np.log(phi)+full[None,:];normalizer=logsumexp(logits,axis=1)
    rho=np.exp(logits-normalizer[:,None]);scale=float(total.sum());weights=total/scale
    value=float((assigned/scale)@full-weights@normalizer)
    gradient=(assigned/scale-weights@rho)[:-1]
    covariance=np.diag(weights@rho)-rho.T@(weights[:,None]*rho)
    return value,gradient,-covariance[:-1,:-1]


def fit_age_mixture(new,total,phi,q,*,conditional=True,initial=None,max_iter=1000,tolerance=1e-7):
    """Fit pre-capture RNA-source shares with fixed phi/q, no kinetic inference."""
    started=time.monotonic();n,t,p,q=validate_inputs(new,total,phi,q);k=p.shape[1]
    if type(max_iter) is not int or max_iter<1 or not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Explicit positive optimization limits required')
    theta=np.ones(k)/k if initial is None else np.array(initial,dtype=float,copy=True)
    old,score=likelihood(theta,n,t,p,q,conditional=conditional);trace=[];converged=False;reason='iteration_limit';m_seconds=0.
    for iteration in range(max_iter):
        gap=float(np.max(score)-theta@score)/t.sum()
        trace.append({'iteration':iteration,'log_likelihood':old,'simplex_stationarity_gap_per_count':gap,'theta':theta.tolist()})
        if gap<=tolerance:converged=True;reason='observed_simplex_stationarity';break
        plus=(p*q)@theta;minus=(p*(1-q))@theta
        assigned=theta*((p*q).T@(n/plus)+(p*(1-q)).T@((t-n)/minus))
        before=time.monotonic()
        if conditional:
            beta=np.log(theta[:-1]/theta[-1]);old_Q=conditional_Q(beta,assigned,t,p)[0]
            def objective(b):
                value,gradient,_=conditional_Q(b,assigned,t,p);return -value,-gradient
            result=minimize(objective,beta,jac=True,method='BFGS',options={'gtol':min(1e-10,tolerance*.01),'maxiter':300})
            new_Q,gradient,_=conditional_Q(result.x,assigned,t,p)
            if not np.isfinite(new_Q) or new_Q<old_Q-1e-12:
                m_seconds+=time.monotonic()-before
                reason='conditional_M_step_not_monotone';break
            if np.max(np.abs(gradient))>max(1e-8,tolerance*.1):
                m_seconds+=time.monotonic()-before
                reason='conditional_M_step_uncertified';break
            updated=softmax(np.r_[result.x,0.])
            trace[-1].update({'Q_before_per_count':old_Q,'Q_after_per_count':new_Q,'M_gradient_max':float(np.max(np.abs(gradient)))})
        else:updated=assigned/t.sum()
        m_seconds+=time.monotonic()-before
        if np.any(updated<=0) or np.any(~np.isfinite(updated)):reason='nonfinite_or_boundary_numerics';break
        new,new_score=likelihood(updated,n,t,p,q,conditional=conditional)
        if new<old-1e-9*max(1.,abs(old)):reason='observed_likelihood_not_monotone';break
        theta=updated;old=new;score=new_score
    gap=float(np.max(score)-theta@score)/t.sum()
    if gap<=tolerance:converged=True;reason='observed_simplex_stationarity'
    if trace[-1]['theta']!=theta.tolist():trace.append({'iteration':iteration+1,'log_likelihood':old,'simplex_stationarity_gap_per_count':gap,'theta':theta.tolist()})
    return {'theta':theta.tolist(),'conditional':conditional,'converged':converged,'reason':reason,
        'log_likelihood':old,'simplex_stationarity_gap_per_count':gap,'trace':trace,'information':information(theta,t,p,q),
        'seconds':time.monotonic()-started,'M_seconds':m_seconds,'reference_phi_fitted':False,'tag_q_fitted':False,
        'fraction_definition':'pre-gene-capture RNA-source shares on the fixed reference panel',
        'global_optimum_certified':False,'joint_concavity_gap_bound_per_count':None if conditional else gap,
        'actual_biological_validation':False}
