"""Conditional-count goodness of fit and independent-half response diagnostics."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy


def counts_pair(control, stimulated, labels):
    a, b = np.asarray(control, float), np.asarray(stimulated, float)
    z = np.asarray(labels)
    if (a.ndim != 2 or a.shape != b.shape or min(a.shape) < 1
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a < 0) or np.any(b < 0)
            or np.any(a != np.rint(a)) or np.any(b != np.rint(b))
            or np.any(a.sum(0) <= 0) or np.any(b.sum(0) <= 0)
            or z.shape != (len(a),) or not np.issubdtype(z.dtype, np.integer)
            or not np.array_equal(np.unique(z), np.arange(len(np.unique(z))))):
        raise ValueError('Aligned integer paired counts, positive type exposures, complete frozen groups required')
    return a, b, z


def _group(x, z):
    out = np.zeros((len(np.unique(z)), x.shape[1]))
    np.add.at(out, z, x)
    return out


def _saturated(successes, totals):
    p = np.divide(successes, totals, out=np.full_like(totals, .5), where=totals > 0)
    return float(np.sum(xlogy(successes, p) + xlogy(totals-successes, 1-p)))


def conditional_fit(control, stimulated, labels):
    """H0: logit P(stim | gene/type total) = beta[program] + gamma[type]."""
    a, b, z = counts_pair(control, stimulated, labels)
    total = a+b
    n, s = _group(total, z), _group(b, z)
    M, K = n.shape
    design = np.zeros((M*K, M-1+K))
    for m in range(M):
        for k in range(K):
            if m:
                design[m*K+k, m-1] = 1
            design[m*K+k, M-1+k] = 1
    if np.linalg.matrix_rank(design[n.ravel() > 0]) != design.shape[1]:
        raise ValueError('Observed support cannot identify all frozen program/type effects')
    scale = float(n.sum())
    nr, sr = n.ravel(), s.ravel()
    initial = np.r_[np.zeros(M-1), np.log(b.sum(0)/a.sum(0))]

    def objective(v):
        eta = design@v
        value = np.sum(sr*np.logaddexp(0, -eta)+(nr-sr)*np.logaddexp(0, eta))/scale
        grad = design.T@(nr*expit(eta)-sr)/scale
        return float(value), grad

    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   options={'maxiter': 2000, 'ftol': 1e-14, 'gtol': 1e-10, 'maxls': 50})
    gradient = float(np.max(np.abs(objective(fit.x)[1])))
    eta = (design@fit.x).reshape(M, K)
    if not fit.success or gradient > 1e-7 or not np.isfinite(eta).all() or np.max(np.abs(eta)) > 25:
        raise ValueError('Conditional null fit failed score/convergence/interior qualification')
    ll = -objective(fit.x)[0]*scale
    gene_sat, group_sat = _saturated(b, total), _saturated(s, n)
    within, interaction = 2*(gene_sat-group_sat), 2*(group_sat-ll)
    if min(within, interaction) < -1e-6:
        raise FloatingPointError('Nested conditional deviance must be nonnegative')
    within, interaction = max(0., within), max(0., interaction)
    return dict(deviance=[within, interaction, within+interaction],
                program_log_odds=[0., *map(float, fit.x[:M-1])],
                type_log_odds=list(map(float, fit.x[M-1:])),
                probability=expit(eta), score_per_count=gradient,
                iterations=int(fit.nit), total_conditioned_RNA=int(total.sum()),
                active_gene_type_pairs=int(np.sum(total > 0)),
                null_fit_qualified=True)


def conditional_bootstrap(control, stimulated, labels, *, repeats, seed):
    if type(repeats) is not int or repeats < 1:
        raise ValueError('A fixed positive complete conditional bootstrap budget is required')
    a, b, z = counts_pair(control, stimulated, labels)
    observed = conditional_fit(a, b, z)
    n = np.asarray(a+b, np.int64)
    p = observed['probability'][z]
    rng = np.random.default_rng(seed)
    draws, failures = [], []
    for repeat in range(repeats):
        simulated = rng.binomial(n, p)
        try:
            result = conditional_fit(n-simulated, simulated, z)
            draws.append(result['deviance'])
        except (ValueError, FloatingPointError) as exc:
            failures.append(dict(repeat=repeat, reason=str(exc)))
    complete = not failures
    samples = np.asarray(draws, float).reshape(-1, 3)
    values = np.asarray(observed['deviance'])
    calibration = None
    if complete:
        calibration = [dict(component=key, observed=float(values[i]),
                            null_median=float(np.median(samples[:, i])),
                            null_q95=float(np.quantile(samples[:, i], .95)),
                            p_conditional_working_model=float((1+np.sum(samples[:, i] >= values[i]))/(repeats+1)))
                       for i, key in enumerate(['within_program', 'program_type_interaction', 'total'])]
    return dict(observed=observed, complete=complete, calibration=calibration,
                requested_repeats=repeats, qualified_repeats=len(draws), failures=failures,
                samples=samples, population_inference=False,
                independent_count_assumption_not_cell_bootstrap=True)


def response_projection(control, stimulated, labels, source_weights, *, pseudocount):
    a, b, z = counts_pair(control, stimulated, labels)
    w = np.asarray(source_weights, float)
    if (w.shape != z.shape or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0
            or not np.isfinite(pseudocount) or pseudocount <= 0):
        raise ValueError('Fixed source-only weights and explicit positive descriptive pseudocount required')
    w = w/w.sum()
    M, K = len(np.unique(z)), a.shape[1]
    mass = np.bincount(z, weights=w, minlength=M)
    if np.any(mass <= 0):
        raise ValueError('Every frozen program needs source-supported mass for weighted diagnosis')
    pa, pb = [(x+pseudocount)/(x+pseudocount).sum(0) for x in (a, b)]
    raw = np.log2(pb/pa)
    centered = raw-np.sum(w[:, None]*raw, axis=0, keepdims=True)
    group = _group(w[:, None]*centered, z)/mass[:, None]
    shared = group.mean(axis=1)
    interaction = group-shared[:, None]
    within = centered-group[z]
    weights = w[:, None]/K
    total_energy = float(np.sum(weights*centered**2))
    energies = [float(np.sum(mass*shared**2)),
                float(np.sum(mass[:, None]*interaction**2)/K),
                float(np.sum(weights*within**2))]
    if not np.isclose(sum(energies), total_energy, atol=1e-10, rtol=1e-10):
        raise FloatingPointError('Orthogonal shared/interaction/within decomposition failed')
    return dict(shared=shared, interaction=interaction, within=within, centered=centered,
                group_response=group, program_mass=mass, weights=w, energies=energies,
                total_energy=total_energy)


def split_reproducibility(left, right):
    if not np.array_equal(left['weights'], right['weights']) or not np.array_equal(left['program_mass'], right['program_mass']):
        raise ValueError('The same frozen groups and weights must describe both halves')
    mass, w = left['program_mass'], left['weights']
    K = left['within'].shape[1]
    shared = float(np.sum(mass*left['shared']*right['shared']))
    interaction = float(np.sum(mass[:, None]*left['interaction']*right['interaction'])/K)
    within = float(np.sum(w[:, None]*left['within']*right['within'])/K)
    total = float(np.sum(w[:, None]*left['centered']*right['centered'])/K)
    if not np.isclose(shared+interaction+within, total, atol=1e-10, rtol=1e-10):
        raise FloatingPointError('Cross-half projection decomposition failed')
    return dict(shared_cross_energy=shared, interaction_cross_energy=interaction,
                within_cross_energy=within, total_cross_energy=total,
                negative_values_not_clipped=True, formal_population_test=False)
