"""Full-support physical witnesses and conservative type-readout outer bounds."""
from time import perf_counter
import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog
from emfm.models.programwise_rna.readout import dual_lower_bound


def allocation_profiles(model):
    profiles = np.zeros((len(model.counts), model.size))
    width = model.types*model.templates
    for m, block in enumerate(model.blocks):
        profiles[np.ix_(block['gene_mask'], np.arange(m*width, (m+1)*width))] = block['reference']
    return profiles


def physical_readout(profiles, weights, counts, type_readout, *, inequalities=None,
                     range_tolerance=1e-7, witness_probability_tolerance=1e-9,
                     witness_score_tolerance=1e-8):
    """LP primal witnesses use ALL supported genes; dual bounds use real-row subsets.

    Witnesses demonstrate numerical near-equivalence only, not an exact symbolic
    equality or a statistical confidence statement. Failed outer bounds alone
    never establish genuine ambiguity.
    """
    started = perf_counter()
    p, w, y, h = [np.asarray(x, float) for x in (profiles, weights, counts, type_readout)]
    g = np.empty((0, len(w))) if inequalities is None else np.asarray(inequalities, float)
    if (p.ndim != 2 or p.shape != (len(y), len(w)) or h.ndim != 2 or h.shape[1] != len(w)
            or g.ndim != 2 or g.shape[1] != len(w) or np.any(p < 0) or np.any(w < 0)
            or np.any(y < 0) or y.sum() <= 0 or abs(w.sum()-1) > 1e-8
            or not all(np.isfinite(x).all() for x in (p, w, y, h, g))
            or not np.allclose(p.sum(axis=0), 1, atol=1e-9, rtol=0)
            or (len(g) and np.min(g@w) < -1e-8)):
        raise ValueError('Normalized nonnegative signatures, physical point and aligned readouts required')
    positive = y > 0
    probability = p@w
    if np.any(probability[positive] <= 0):
        raise ValueError('Observed support must have positive fitted probability')
    supported = p[positive]
    scaled = supported/supported.mean(axis=1, keepdims=True)
    centered = scaled-scaled.mean(axis=1, keepdims=True)
    _, r, pivot = qr(centered.T, pivoting=True, mode='economic')
    diag = np.abs(np.diag(r))
    rank = int(np.sum(diag > max(1e-12, float(np.max(diag, initial=0))*1e-10)))
    selected = pivot[:rank]
    full_a = np.row_stack([np.ones(len(w)), scaled])
    full_b = full_a@w
    full_b[0] = 1.
    a = np.row_stack([np.ones(len(w)), scaled[selected]])
    b = a@w
    b[0] = 1.
    eps = np.finfo(float).eps
    gamma = len(w)*eps/(1-len(w)*eps)
    rhs_error = (8*gamma+16*eps)*np.maximum(1, np.max(np.abs(a), axis=1))
    rhs_error[0] = 0.
    frequency = y/y.sum()
    loss = -float(frequency[positive]@np.log(probability[positive]))
    records = []
    for k, c in enumerate(h):
        directions = []
        for sign in (1., -1.):
            options = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}
            kwargs = {'A_ub': -g, 'b_ub': np.zeros(len(g))} if len(g) else {}
            outer = linprog(sign*c, A_eq=a, b_eq=b, bounds=(0., None), method='highs', options=options, **kwargs)
            certificate = None
            if outer.success:
                mu = -np.asarray(outer.ineqlin.marginals) if len(g) else np.empty(0)
                # Any nonnegative inequality multiplier is valid; clip only its
                # numerical sign error, not a primal weight or a prediction.
                mu = np.maximum(mu, 0.)
                certificate = dual_lower_bound(np.row_stack([a, g]), np.r_[b, np.zeros(len(g))],
                                               sign*c, np.r_[outer.eqlin.marginals, mu],
                                               np.r_[rhs_error, np.zeros(len(g))])
            witness = linprog(sign*c, A_eq=full_a, b_eq=full_b, bounds=(0., None), method='highs', options=options, **kwargs)
            primal = {'optimizer_success': bool(witness.success), 'message': str(witness.message), 'accepted': False}
            if witness.success:
                x = np.asarray(witness.x)
                pred = p@x
                feasible = bool(np.min(x) >= 0 and abs(x.sum()-1) <= 1e-9
                                and (not len(g) or np.min(g@x) >= -1e-9) and np.all(pred[positive] > 0))
                score = -float(frequency[positive]@np.log(pred[positive])) if np.all(pred[positive] > 0) else None
                error = float(np.max(np.abs(pred[positive]-probability[positive])))
                change = abs(score-loss) if score is not None else None
                primal.update({'allocation': x, 'type_fraction': float(c@x), 'minimum_weight': float(x.min()),
                               'mass_error': abs(float(x.sum())-1), 'max_supported_probability_error': error,
                               'negative_log_score_per_read': score, 'score_difference': change,
                               'full_supported_scaled_residual': float(np.max(np.abs(full_a@x-full_b))),
                               'minimum_budget_slack': float(np.min(g@x)) if len(g) else None,
                               'accepted': bool(feasible and error <= witness_probability_tolerance
                                                and change <= witness_score_tolerance)})
            directions.append({'direction': sign, 'dual_certificate': certificate, 'witness': primal})
        lower = max(0., directions[0]['dual_certificate']['lower_bound']) if directions[0]['dual_certificate'] else 0.
        upper = min(1., -directions[1]['dual_certificate']['lower_bound']) if directions[1]['dual_certificate'] else 1.
        actual = float(c@w)
        if lower > actual+1e-9 or upper < actual-1e-9:
            raise FloatingPointError('Outer bounds exclude original feasible point')
        accepted = [d['witness']['type_fraction'] for d in directions if d['witness']['accepted']]+[actual]
        records.append({'type': k, 'lower': lower, 'upper': upper, 'outer_width': max(0., upper-lower),
                        'accepted_witness_difference': max(accepted)-min(accepted), 'directions': directions})
    return {'converged': all(r['outer_width'] <= range_tolerance for r in records), 'types': records,
            'maximum_outer_width': max(r['outer_width'] for r in records),
            'maximum_accepted_witness_difference': max(r['accepted_witness_difference'] for r in records),
            'witness_uses_full_supported_gene_equations': True, 'selected_supported_gene_rows': np.flatnonzero(positive)[selected],
            'range_tolerance': range_tolerance, 'witness_probability_tolerance': witness_probability_tolerance,
            'witness_score_tolerance': witness_score_tolerance, 'new_fits': 0,
            'statistical_confidence_claim': False, 'seconds': perf_counter()-started}
