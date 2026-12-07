"""Fixed source-only budget settings, with separate optimization/readout gates."""
import numpy as np
from emfm.models.program_budget import ProgramBudget, fit_budget
from emfm.models.program_budget.readout import allocation_profiles, physical_readout


def fit_program_case(counts, reference, method, parts, plan, *, raw_joint=None, allow_fractional_counts=False):
    rule = plan['budget_methods'][method]
    key = rule['partition']
    if key not in parts:
        return {'converged': False, 'status': 'source_partition_failed'}
    model = ProgramBudget(counts, reference, parts[key], expansion=rule['expansion'],
                          allow_fractional_counts=allow_fractional_counts)
    fit = fit_budget(model, solver=rule['solver'], max_iterations=plan['budget_em_iterations'] if rule['solver'] == 'em' else plan['fit_settings']['max_iterations'],
                     score_tolerance=plan['fit_settings']['score_tolerance'])
    p = allocation_profiles(model)
    # Each block's components have type-major order, repeated across programs.
    h = np.tile(np.repeat(np.eye(model.types), model.templates, axis=1), (1, len(model.blocks)))
    supported = np.row_stack([p[np.asarray(counts)>0], np.ones(model.size)])
    _, s, right = np.linalg.svd(supported, full_matrices=len(supported) < model.size)
    rank = int(np.sum(s > max(1e-12, s[0]*1e-10)))
    effect = float(np.linalg.norm(h@right[rank:].T)) if rank < model.size else 0.
    if effect <= 1e-8:
        readout = {'converged': True, 'scope': 'sufficient full-support affine type-readout condition',
                   'support_rank': rank, 'nullspace_type_effect': effect, 'not_statistical_confidence': True}
    else:
        readout = physical_readout(p, np.asarray(fit['allocation']).ravel(), counts, h,
                                   inequalities=model.constraints, range_tolerance=plan['readout_range_tolerance'])
    return {**fit, 'likelihood_converged': fit['converged'], 'readout': readout,
            'converged': bool(fit['converged'] and readout['converged']),
            'status': 'budget_likelihood_and_readout_passed' if fit['converged'] and readout['converged'] else 'failed_budget_gap_or_readout',
            'program_partition': key, 'source_budget_lower': model.lower, 'source_budget_upper': model.upper,
            'history': fit['history'][-5:], 'history_length': len(fit['history'])}
