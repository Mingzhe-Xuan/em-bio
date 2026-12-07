"""Source-only gene programs from conditional RNA allocation evidence."""
from time import perf_counter
import numpy as np
from scipy.special import logsumexp


class ConditionalPrograms:
    def __init__(self, counts_by_type, groups=4, *, profile_prior=1., weight_prior=1.,
                 allow_fractional_counts=False, evidence_weights=None,
                 collapse_uninformative=False):
        self.counts = [np.asarray(x, float) for x in counts_by_type]
        if (not self.counts or any(x.ndim != 2 or min(x.shape) < 1 for x in self.counts)
                or any(x.shape[0] != self.counts[0].shape[0] for x in self.counts)
                or any(not np.isfinite(x).all() or np.any(x < 0) for x in self.counts)
                or any(not np.isfinite(x.sum()) or x.sum() <= 0 or np.any(x.sum(axis=0) <= 0) for x in self.counts)
                or (not allow_fractional_counts and any(np.any(x != np.rint(x)) for x in self.counts))
                or type(groups) is not int or not 1 <= groups <= len(self.counts[0])
                or not np.isfinite(profile_prior) or profile_prior <= 0
                or not np.isfinite(weight_prior) or weight_prior <= 0):
            raise ValueError('Aligned nonnegative real source counts with positive source exposures; fractional weights need explicit permission')
        self.groups = groups
        self.genes = len(self.counts[0])
        self.exposures = [x.sum(axis=0) for x in self.counts]
        self.baselines = [n/n.sum() for n in self.exposures]
        self.total = float(sum(x.sum() for x in self.counts))
        self.profile_prior = float(profile_prior)
        self.weight_prior = float(weight_prior)
        self.integer_input = all(np.all(x == np.rint(x)) for x in self.counts)
        if type(collapse_uninformative) is not bool:
            raise ValueError('Explicit boolean collapse_uninformative required')
        self.collapse_uninformative = collapse_uninformative
        self.informative = sum(x.sum(axis=1) for x in self.counts)>0
        self.weighted_evidence = evidence_weights is not None
        if evidence_weights is not None:
            w=[np.asarray(v,float) for v in evidence_weights]
            if (len(w)!=len(self.counts) or any(v.shape!=(self.genes,) or not np.isfinite(v).all()
                    or np.any(v<=0) or np.any(v>1) for v in w)):
                raise ValueError('One positive gene weight at most one per actual type required')
            self.counts=[x*v[:,None] for x,v in zip(self.counts,w)]

    def evaluate(self, profiles, weights):
        omega = np.asarray(weights, float)
        if (len(profiles) != len(self.counts) or omega.shape != (self.groups,)
                or not np.isfinite(omega).all() or np.any(omega <= 0) or abs(omega.sum()-1) > 1e-9):
            raise ValueError('Positive aligned program weights required')
        scores = np.broadcast_to(np.log(omega), (self.genes, self.groups)).copy()
        prior = self.weight_prior/self.groups*float(np.log(omega).sum())
        for x, p, base in zip(self.counts, profiles, self.baselines):
            p = np.asarray(p, float)
            if (p.shape != (self.groups, x.shape[1]) or not np.isfinite(p).all() or np.any(p <= 0)
                    or not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)):
                raise ValueError('Positive source-allocation simplex for every program/type required')
            scores += x@np.log(p).T
            prior += self.profile_prior*float(np.sum(base[None, :]*np.log(p)))
        normalizer = logsumexp(scores, axis=1)
        responsibility = np.exp(scores-normalizer[:, None])
        return {'objective_per_source_RNA': -float(normalizer.sum()+prior)/self.total,
                'conditional_log_score': float(normalizer.sum()), 'log_prior': prior,
                'responsibilities': responsibility}

    def m_step(self, responsibility, *, collapse_uninformative=None):
        z = np.asarray(responsibility, float)
        if (z.shape != (self.genes, self.groups) or not np.isfinite(z).all() or np.any(z < 0)
                or not np.allclose(z.sum(axis=1), 1, atol=1e-9, rtol=0)):
            raise ValueError('Gene-aligned source-only program responsibilities required')
        collapsed = self.collapse_uninformative if collapse_uninformative is None else collapse_uninformative
        selected = z[self.informative] if collapsed else z
        weights = (selected.sum(axis=0)+self.weight_prior/self.groups)/(len(selected)+self.weight_prior)
        profiles = []
        for x, base in zip(self.counts, self.baselines):
            mass = z.T@x+self.profile_prior*base[None, :]
            profiles.append(mass/mass.sum(axis=1, keepdims=True))
        return profiles, weights


def hard_partition(responsibilities):
    z = np.asarray(responsibilities, float)
    if (z.ndim != 2 or min(z.shape) < 1 or not np.isfinite(z).all() or np.any(z < 0)
            or not np.allclose(z.sum(axis=1), 1, atol=1e-9, rtol=0)):
        raise ValueError('Normalized gene responsibilities required')
    labels = np.argmax(z, axis=1)
    if not np.array_equal(np.unique(labels), np.arange(z.shape[1])):
        raise ValueError('An empty hard program is ineligible; no invented repair')
    return labels


def fit_programs(model, starts, *, max_iterations=2000, objective_tolerance=1e-11,
                 parameter_tolerance=1e-8):
    if (not starts or type(max_iterations) is not int or max_iterations < 1
            or not np.isfinite([objective_tolerance, parameter_tolerance]).all()
            or min(objective_tolerance, parameter_tolerance) <= 0):
        raise ValueError('Explicit source-only starts and positive convergence settings required')
    began = perf_counter(); trials = []; candidates = []
    for name, labels in starts:
        before = perf_counter(); labels = np.asarray(labels)
        if labels.shape != (model.genes,) or not np.issubdtype(labels.dtype, np.integer) or not np.array_equal(np.unique(labels), np.arange(model.groups)):
            raise ValueError('Every initialization must cover all fixed programs')
        # Both EM augmentations start at the same original source parameters.
        profiles, weights = model.m_step(np.eye(model.groups)[labels],collapse_uninformative=False)
        answer = model.evaluate(profiles, weights); history = [answer['objective_per_source_RNA']]
        passed = False; change = None
        for iteration in range(max_iterations):
            new_profiles, new_weights = model.m_step(answer['responsibilities'])
            new = model.evaluate(new_profiles, new_weights)
            change = max(float(np.max(np.abs(new_weights-weights))),
                         max(float(np.max(np.abs(a-b))) for a, b in zip(new_profiles, profiles)))
            loss = new['objective_per_source_RNA']
            if not np.isfinite(loss) or loss > history[-1]+1e-11:
                raise FloatingPointError('Conditional-program MAP EM must be monotone')
            difference = abs(loss-history[-1]); history.append(loss)
            profiles, weights, answer = new_profiles, new_weights, new
            if difference <= objective_tolerance and change <= parameter_tolerance:
                passed = True; break
        try:
            labels = hard_partition(answer['responsibilities']); partition_ok = True
        except ValueError:
            labels = None; partition_ok = False
        valid = bool(passed and partition_ok)
        trial = {'start': name, 'converged': valid, 'EM_fixed_point_passed': passed,
                 'all_hard_programs_present': partition_ok, 'iterations': iteration+1,
                 'objective_per_source_RNA': answer['objective_per_source_RNA'],
                 'parameter_change': change, 'objective_history': history,
                 'seconds': perf_counter()-before}
        trials.append(trial)
        candidates.append((answer['objective_per_source_RNA'], valid, name, labels, profiles, weights, answer))
    eligible = [c for c in candidates if c[1]]
    _, valid, name, labels, profiles, weights, answer = min(eligible or candidates, key=lambda c:c[0])
    z = answer['responsibilities']
    entropy = -np.sum(np.where(z > 0, z*np.log(np.maximum(z, np.finfo(float).tiny)), 0), axis=1)
    return {'converged': valid, 'status': 'source_MAP_fixed_point_and_partition_passed' if valid else 'source_program_fit_ineligible',
            'labels': labels, 'profiles': profiles, 'weights': weights, 'responsibilities': z,
            'objective_per_source_RNA': answer['objective_per_source_RNA'], 'selected_start': name,
            'trials': trials, 'seconds': perf_counter()-began, 'integer_source_counts': model.integer_input,
            'actual_source_widths': [x.shape[1] for x in model.counts],
            'exposures': model.exposures, 'mean_gene_posterior_entropy': float(entropy.mean()),
            'uninformative_genes': int(np.sum(sum(x.sum(axis=1) for x in model.counts) == 0)),
            'global_optimum_claim': False, 'source_programs_are_verified_pathways': False,
            'query_expression_or_truth_used': False, 'novel_algorithm_claim': False}
