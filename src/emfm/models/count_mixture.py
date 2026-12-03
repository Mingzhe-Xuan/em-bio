"""Known-reference multinomial unmixing; weights represent measurable read shares."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize


def _objective_gradient(weights, relative_counts, profiles):
    probabilities = profiles @ weights
    return (-float(relative_counts @ np.log(probabilities)),
            -(profiles.T @ (relative_counts / probabilities)))


def _em_map(weights, relative, profiles):
    allocation = weights * (profiles.T @ (relative / (profiles @ weights)))
    return allocation / allocation.sum()


def _squarem_fit(weights, relative, profiles, max_maps, tol, objective):
    """Squared EM extrapolation with positive-simplex and monotone safeguards.

    Uses the established SQUAREM norm-ratio step (Du and Varadhan, JSS 2020).
    This constrained variant backtracks to two ordinary EM maps whenever the
    trial leaves the open simplex or worsens that fallback objective.
    """
    history=[objective];maps=0;cycles=0;objectives=1;accepted=0;attempts=0;converged=False
    while maps < max_maps:
        cycles+=1;first=_em_map(weights,relative,profiles);maps+=1
        residual=first-weights
        if np.max(np.abs(residual))<=tol or maps==max_maps:
            current=_objective_gradient(first,relative,profiles)[0];objectives+=1
            history.append(current);weights=first
            converged=bool(np.max(np.abs(residual))<=tol)
            break
        second=_em_map(first,relative,profiles);maps+=1
        current=_objective_gradient(second,relative,profiles)[0];objectives+=1
        if np.max(np.abs(second-first))<=tol:
            history.append(current);weights=second;converged=True;break
        curvature=second-2*first+weights;denominator=float(curvature@curvature)
        alpha=min(1e6,max(1.0,float(np.sqrt(float(residual@residual)/denominator)))) if denominator>0 else 1.0
        updated=second
        for _ in range(12):
            if alpha<=1+1e-8 or maps==max_maps:break
            trial=weights+2*alpha*residual+alpha*alpha*curvature;attempts+=1
            if np.isfinite(trial).all() and np.all(trial>0):
                trial/=trial.sum();stabilized=_em_map(trial,relative,profiles);maps+=1
                value=_objective_gradient(stabilized,relative,profiles)[0];objectives+=1
                if value<=current:
                    updated=stabilized;current=value;accepted+=1;break
            alpha=(alpha+1)/2
        if current>history[-1]+1e-10:
            raise FloatingPointError('Safeguarded squared EM objective increased')
        history.append(current);weights=updated
    return weights,history,cycles,converged,{'em_map_evaluations':maps,'objective_evaluations':objectives,
        'accepted_extrapolations':accepted,'backtracking_attempts':attempts,
        'map_budget':max_maps,'acceleration':'Existing squared EM extrapolation with explicit positive-simplex backtracking; not a new optimizer'}


def fit_count_mixture(counts, profiles, *, solver='em', initial=None, max_iter=1000, tol=1e-9):
    """Fit one sample against a fixed, positive, column-normalized reference.

    Smoothing/selection of reference genes belongs to the training protocol.
    The returned likelihood omits the parameter-independent multinomial factor.
    """
    started = perf_counter()
    counts, profiles = np.asarray(counts, dtype=float), np.asarray(profiles, dtype=float)
    if (counts.ndim != 1 or profiles.ndim != 2 or profiles.shape[0] != counts.size
            or profiles.shape[1] < 1 or counts.size < 1
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(counts.sum()) or counts.sum() <= 0
            or not np.isfinite(profiles).all() or np.any(profiles <= 0)
            or not np.allclose(profiles.sum(axis=0), 1, rtol=0, atol=1e-10)):
        raise ValueError('Positive count total and finite positive column-normalized profiles required')
    if solver not in ('em', 'slsqp', 'squarem') or not isinstance(max_iter, int) or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('Explicit supported solver, positive iteration budget and tolerance required')
    k = profiles.shape[1]
    weights = np.full(k, 1 / k) if initial is None else np.asarray(initial, dtype=float).copy()
    if (weights.shape != (k,) or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError('Strictly positive simplex initialization required')
    relative = counts / counts.sum()
    objective = _objective_gradient(weights, relative, profiles)[0]
    history, converged = [objective], False
    diagnostics={}
    if solver == 'em':
        for iteration in range(1, max_iter + 1):
            updated = _em_map(weights,relative,profiles)
            current = _objective_gradient(updated, relative, profiles)[0]
            if current > history[-1] + 1e-10:
                raise FloatingPointError('Multinomial EM objective increased')
            history.append(current)
            change = np.max(np.abs(updated - weights)); weights = updated
            if change <= tol:
                converged = True
                break
        message = 'weight change tolerance reached' if converged else 'iteration budget exhausted'
        diagnostics={'em_map_evaluations':iteration,'objective_evaluations':len(history)}
    elif solver=='squarem':
        weights,history,iteration,converged,diagnostics=_squarem_fit(weights,relative,profiles,max_iter,tol,objective)
        message='ordinary EM fixed-point tolerance reached' if converged else 'EM-map budget exhausted'
    else:
        result = minimize(_objective_gradient, weights, args=(relative, profiles), jac=True,
                          method='SLSQP', bounds=[(0, 1)] * k,
                          constraints=[{'type':'eq', 'fun':lambda w:w.sum()-1,
                                        'jac':lambda w:np.ones_like(w)}],
                          options={'maxiter':max_iter, 'ftol':tol})
        if (not np.isfinite(result.x).all() or np.min(result.x) < -1e-8
                or abs(result.x.sum() - 1) > 1e-8):
            raise FloatingPointError('Direct solver returned infeasible mixture weights')
        weights = np.maximum(result.x, 0); weights /= weights.sum()
        history.append(_objective_gradient(weights, relative, profiles)[0])
        iteration, converged, message = int(result.nit), bool(result.success), str(result.message)
    gradient=_objective_gradient(weights,relative,profiles)[1]
    duality_gap=max(0.0,float(gradient@weights-np.min(gradient)))
    return {'weights':weights, 'solver':solver, 'iterations':iteration, 'converged':converged,
            'frank_wolfe_gap_per_read':duality_gap,
            'gap_scope':'Convex per-read negative-loglikelihood suboptimality upper bound, apart from floating-point error',
            **diagnostics,
            'message':message, 'objective_history_per_read':history,
            'objective_history_scope':{'em':'all EM iterations','squarem':'all accepted outer cycles; trial values omitted',
                                       'slsqp':'initial/final direct objective'}[solver],
            'count_total':float(counts.sum()), 'seconds':perf_counter()-started,
            'target':'measurable read contribution; RNA mass or cell fraction requires external calibration'}


def rna_fractions_from_read_weights(weights, source_yields):
    """Convert using supplied positive per-source read yield per unit RNA mass."""
    weights, yields = np.asarray(weights, dtype=float), np.asarray(source_yields, dtype=float)
    if (weights.ndim < 1 or yields.ndim != 1 or yields.size < 1 or weights.shape[-1] != yields.size
            or not np.isfinite(weights).all() or not np.isfinite(yields).all()
            or np.any(weights < 0) or np.any(weights.sum(axis=-1) <= 0) or np.any(yields <= 0)):
        raise ValueError('Nonnegative nonempty weights and positive source RNA yields required')
    mass = weights / yields
    if (not np.isfinite(mass).all() or not np.isfinite(mass.sum(axis=-1)).all()
            or np.any(mass.sum(axis=-1) <= 0)):
        raise ValueError('Finite RNA mass conversion required')
    return mass / mass.sum(axis=-1, keepdims=True)
