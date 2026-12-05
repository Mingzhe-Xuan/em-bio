"""Reproduce fixed tiny population checks; never loads actual biological data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import CellPoolSettings, fit_cell_pool_em


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/cell-pool-hypotheses-v1.json'))
    parser.add_argument('--output', type=Path, default=Path('results/research-innovation/cell-pool-em-population-repro-v1.json'))
    args = parser.parse_args()
    configuration = args.config.read_bytes()
    config = json.loads(configuration)
    phi = np.array([[.85, .2], [.15, .8]])
    rows = []
    populations = [('iid', .2, np.array([.64, .32, .04])),
                   ('clumped', .3, np.array([.56, .28, .16]))]
    for name, p, omega in populations:
        depth, a = 12, 4.
        y = np.arange(depth+1)
        r = np.array([0., a/(1+a), 1.])
        gene = phi[0, 1]+(phi[0, 0]-phi[0, 1])*r
        probability = binom.pmf(y[:, None], depth, gene[None, :])@omega
        counts = np.c_[y, depth-y]
        entropy_loglik = float(probability@np.log(probability))
        for variant in config['implemented_variants']+config['oracle_controls']:
            settings = CellPoolSettings(**(config['settings_defaults']|variant['overrides']))
            initial = np.log(variant['initial_relative_yields']) if 'initial_relative_yields' in variant else None
            fit = fit_cell_pool_em(counts, phi, 2, weights=probability,
                                   settings=settings, initial_log_yields=initial)
            rows.append({
                'population': name, 'true_A_cell_fraction': p, 'true_A_relative_yield': a,
                'true_count_probabilities': omega.tolist(), 'variant': variant['id'],
                'estimated_A_cell_fraction': float(fit.cell_fractions[0]),
                'estimated_A_relative_yield': float(fit.relative_rna_yields[0]),
                'expected_loglikelihood': fit.log_likelihood_trace[-1],
                'population_KL': entropy_loglik-fit.log_likelihood_trace[-1],
                'absolute_cell_fraction_error': abs(float(fit.cell_fractions[0])-p),
                'iterations': fit.iterations, 'converged': fit.converged,
                'minimum_loglikelihood_increment': min(np.diff(fit.log_likelihood_trace)),
                'settings': fit.settings,
                'estimated_count_probabilities': {str(k): v.tolist() for k, v in fit.count_probabilities_by_size.items()},
            })
    out = {
        'scope': 'Tiny deterministic population-outcome cross-entropy check; no finite-sample uncertainty or real biology, no timing or novelty benchmark.',
        'configuration_sha256': hashlib.sha256(configuration).hexdigest(),
        'construction': {'pool_size': 2, 'read_depth': 12, 'reference': phi.tolist(),
                         'clumped_count_law': 'omega=(.56,.28,.16), also DM(m=2,p_A=.3,concentration=2).'},
        'all_variants': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'rows': len(rows),
                      'all_converged': all(r['converged'] for r in rows),
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
