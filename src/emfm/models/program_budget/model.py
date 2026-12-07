"""RNA program budgets couple otherwise independent conditional signatures."""
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize, minimize_scalar
from emfm.models.programwise_rna import ProgramwiseRNA


def bounded_multinomial(a, lower, upper):
    """Maximize sum a_m log b_m on a box intersected with sum b=1."""
    a, lower, upper = [np.asarray(x, float) for x in (a, lower, upper)]
    if (a.ndim != 1 or lower.shape != a.shape or upper.shape != a.shape
            or not all(np.isfinite(x).all() for x in (a, lower, upper))
            or np.any(a < 0) or np.any(lower < 0) or np.any(upper > 1)
            or np.any(lower > upper) or lower.sum() > 1+1e-12 or upper.sum() < 1-1e-12):
        raise ValueError('Feasible finite multinomial budget box required')
    at_zero = np.where(a > 0, upper, lower)
    if at_zero.sum() <= 1:
        b = at_zero.copy()
    else:
        high = max(1., float(a.sum()))
        while np.clip(a/high, lower, upper).sum() > 1:
            high *= 2
        low = 0.
        for _ in range(90):
            mid = (low+high)/2
            if np.clip(a/mid, lower, upper).sum() > 1:
                low = mid
            else:
                high = mid
        b = np.clip(a/high, lower, upper)
    remaining = 1-float(b.sum())
    for j in range(len(b)):
        change = np.clip(remaining, lower[j]-b[j], upper[j]-b[j])
        b[j] += change
        remaining -= change
    if abs(remaining) > 1e-10:
        raise FloatingPointError('Budget mass correction failed')
    return b


class ProgramBudget:
    def __init__(self, counts, reference, groups, *, expansion=0., allow_fractional_counts=False):
        if not np.isfinite(expansion) or not 0 <= expansion <= 1:
            raise ValueError('Source budget expansion must lie in [0,1]')
        old = ProgramwiseRNA(counts, reference, groups, allow_fractional_counts=allow_fractional_counts)
        self.counts, self.frequency, self.groups = old.counts, old.frequency, old.groups
        self.types, self.templates = old.types, old.templates
        self.blocks = old.blocks
        self.shape = (len(old.blocks), self.types, self.templates)
        self.size = int(np.prod(self.shape))
        self.source_mass = np.stack([b['source_group_mass'].reshape(self.types, self.templates) for b in self.blocks])
        self.lower = (1-expansion)*self.source_mass.min(axis=2)
        self.upper = (1-expansion)*self.source_mass.max(axis=2)+expansion
        self.expansion = float(expansion)
        self.initial = self.source_mass/(self.types*self.templates)
        self.constraints = self.budget_matrix()

    def budget_matrix(self):
        readout = np.zeros((self.types, self.size))
        local = np.zeros((len(self.blocks)*self.types, self.size))
        index = np.arange(self.size).reshape(self.shape)
        for k in range(self.types):
            readout[k, index[:, k].ravel()] = 1
        for m in range(len(self.blocks)):
            for k in range(self.types):
                local[m*self.types+k, index[m, k]] = 1
        repeated = np.tile(readout, (len(self.blocks), 1))
        return np.row_stack([local-self.lower.ravel()[:, None]*repeated,
                             self.upper.ravel()[:, None]*repeated-local])

    def validate(self, weights, tolerance=1e-8):
        v = np.asarray(weights, float).reshape(self.shape)
        if (not np.isfinite(v).all() or np.min(v) < -tolerance or abs(v.sum()-1) > tolerance
                or np.min(self.constraints@v.ravel()) < -tolerance):
            raise ValueError('Nonnegative mass-one allocation satisfying RNA budgets required')
        return v

    def evaluate(self, weights):
        v = np.asarray(weights, float).reshape(self.shape)
        p = np.zeros(len(self.counts))
        gradient = np.zeros(self.shape)
        for m, block in enumerate(self.blocks):
            mask = block['gene_mask']
            p[mask] = block['reference']@v[m].ravel()
            positive = self.counts[mask] > 0
            if np.any(p[mask][positive] <= 0):
                return np.inf, np.full(self.size, np.nan), p
            ratio = np.divide(self.frequency[mask], p[mask], out=np.zeros(mask.sum()), where=p[mask] > 0)
            gradient[m] = -(block['reference'].T@ratio).reshape(self.types, self.templates)
        positive = self.counts > 0
        return -float(self.frequency[positive]@np.log(p[positive])), gradient.ravel(), p

    def linear_oracle(self, gradient):
        g = np.asarray(gradient, float).reshape(self.shape)
        if not np.isfinite(g).all():
            raise ValueError('Finite gradient required')
        donors = g.argmin(axis=2)
        costs = g.min(axis=2)
        programs = np.empty_like(costs)
        for k in range(self.types):
            b = self.lower[:, k].copy()
            remaining = 1-float(b.sum())
            for m in np.argsort(costs[:, k], kind='stable'):
                change = min(remaining, self.upper[m, k]-b[m])
                b[m] += change
                remaining -= change
            programs[:, k] = b
        k = int(np.argmin(np.sum(costs*programs, axis=0)))
        vertex = np.zeros(self.shape)
        for m in range(len(self.blocks)):
            vertex[m, k, donors[m, k]] = programs[m, k]
        return vertex.ravel()

    def em_map(self, weights):
        v = self.validate(weights)
        _, gradient, _ = self.evaluate(v)
        posterior = v*(-gradient.reshape(self.shape))
        program_type = posterior.sum(axis=2)
        types = program_type.sum(axis=0)
        result = np.zeros_like(v)
        for k in range(self.types):
            if types[k] == 0:
                continue
            b = bounded_multinomial(program_type[:, k], self.lower[:, k], self.upper[:, k])
            for m in range(len(self.blocks)):
                donor = posterior[m, k]/program_type[m, k] if program_type[m, k] else np.full(self.templates, 1/self.templates)
                result[m, k] = types[k]*b[m]*donor
        return self.validate(result).ravel()


def fit_budget(model, *, solver='direct', max_iterations=2000, score_tolerance=1e-6):
    """Same likelihood and feasible family; explicit global linear-oracle gap."""
    if solver not in ('direct', 'em') or max_iterations < 1 or not 0 < score_tolerance < 1:
        raise ValueError('Explicit direct/EM solver and positive budget/tolerance required')
    started = perf_counter()
    v = model.initial.ravel().copy()
    history = []
    optimizer = None
    if solver == 'direct':
        fit = minimize(lambda w: model.evaluate(w)[:2], v, jac=True, method='SLSQP',
                       bounds=Bounds(np.zeros(model.size), np.ones(model.size)),
                       constraints=[LinearConstraint(np.ones((1, model.size)), 1., 1.),
                                    LinearConstraint(model.constraints, 0., np.inf)],
                       options={'maxiter': max_iterations, 'ftol': min(1e-11, score_tolerance*1e-4)})
        optimizer = {'success': bool(fit.success), 'status': str(fit.message), 'iterations': int(fit.nit)}
        try:
            candidate = model.validate(fit.x, tolerance=1e-10).ravel()
            if model.evaluate(candidate)[0] <= model.evaluate(v)[0] and np.min(candidate) >= 0:
                v = candidate
        except ValueError:
            pass
    for iteration in range(max_iterations):
        loss, gradient, p = model.evaluate(v)
        vertex = model.linear_oracle(gradient)
        # Explicit feasible linear minimum, with a conservative arithmetic margin.
        margin = 128*np.finfo(float).eps*model.size*(1+float(np.max(np.abs(gradient))))
        gap = max(0., float(gradient@(v-vertex)))+margin
        history.append({'iteration': iteration, 'negative_log_score_per_read': loss, 'global_gap_per_read': gap})
        if gap <= score_tolerance:
            break
        if solver == 'em':
            candidate = model.em_map(v)
        else:
            direction = vertex-v
            step = minimize_scalar(lambda t: model.evaluate(v+t*direction)[0], bounds=(0., 1.), method='bounded', options={'xatol': 1e-12}).x
            candidate = v+step*direction
        new_loss = model.evaluate(candidate)[0]
        if not np.isfinite(new_loss) or new_loss > loss+1e-11:
            raise FloatingPointError('Matched objective must decrease')
        # Keep the evaluated point when the iteration budget is exhausted.
        if iteration+1 < max_iterations:
            v = candidate
    model.validate(v)
    return {'weights': v.reshape(model.shape).sum(axis=(0, 2)), 'allocation': v.reshape(model.shape),
            'probability': p, 'negative_log_score_per_read': loss, 'global_convex_gap_per_read': gap,
            'global_objective_lower_bound_per_read': loss-gap, 'converged': bool(gap <= score_tolerance),
            'status': 'global_budget_gap_passed' if gap <= score_tolerance else 'budget_iteration_limit',
            'solver': solver, 'history': history, 'optimizer': optimizer, 'seconds': perf_counter()-started,
            'expansion': model.expansion, 'feasible_set_convex': True, 'query_truth_used_for_inference': False,
            'data_identifies_type_readout_claim': False, 'novel_algorithm_claim': False}
