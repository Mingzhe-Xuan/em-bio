"""Independent initial-size stress, using the unchanged general branching simulator."""
import numpy as np
from scipy.special import zeta
from common import prior_module


class SimulationResourceLimit(RuntimeError): pass


def expected_multiplier(law):
    if law['kind']=='pareto_floor':
        if law['shape']<=1:raise ValueError('Finite-mean Pareto shape required')
        return float(zeta(law['shape'],1.))
    if law['kind']=='one_or_two':
        if not 0<=law['probability_two']<=1:raise ValueError('Probability required')
        return 1+float(law['probability_two'])
    raise ValueError('Unknown size law')


def draw_multipliers(n,law,rng):
    expected_multiplier(law)
    if law['kind']=='pareto_floor':
        values=np.floor(1+rng.pareto(law['shape'],size=n))
        if not np.all(np.isfinite(values)) or np.any(values<1) or np.any(values>=np.iinfo(np.int64).max):
            raise SimulationResourceLimit('Initial multiplier exceeds integer resource representation; no resample')
        return values.astype(np.int64)
    return 1+(rng.random(n)<law['probability_two']).astype(np.int64)


def simulate_size_stress(n,case,base,law,seed,limits):
    if type(n) is not int or n<1:raise ValueError('Positive clone count required')
    rng=np.random.default_rng(seed);source=prior_module('lineage_temporal/simulation.py','bounded_prior_simulator')
    compositions=np.asarray(base['initial_compositions'],dtype=np.int64)
    probabilities=np.asarray(base['initial_probabilities'],float)
    initial=compositions[rng.choice(len(compositions),size=n,p=probabilities)]
    multipliers=draw_multipliers(n,law,rng)
    largest=max(int(initial[i].sum())*int(multipliers[i]) for i in range(n))
    if largest>limits['max_cells_per_clone']:
        raise SimulationResourceLimit('Initial cells '+str(largest)+' exceed resource bound; no clipping or resample')
    initial=initial*multipliers[:,None];counts=initial.copy();arrays={'initial_multiplier':multipliers};events=0
    q=np.asarray(case['capture'],float);h=np.asarray(base['harvest'],float)
    for time in range(3):
        arrays['actual_'+str(time)]=counts.copy()
        removed=rng.binomial(counts,h[time]);arrays['removed_'+str(time)]=removed
        arrays['observed_'+str(time)]=rng.binomial(removed,q[time]);counts=counts-removed
        if time<2:
            following=np.zeros_like(counts)
            for clone in range(n):
                try:
                    following[clone],number=source.advance(counts[clone],base['intervals'][time],case['rates'],rng,
                        max_events=limits['max_events_per_clone_interval'],max_cells=limits['max_cells_per_clone'])
                except RuntimeError as error:
                    if str(error)!='Resource bound reached; refuse trajectory truncation':raise
                    raise SimulationResourceLimit(str(error)) from error
                events+=number
            counts=following
    return arrays,{'branching_events':events,'largest_initial_clone':largest,
                   'initial_cells':int(initial.sum()),'empirical_multiplier_mean':float(multipliers.mean()),
                   'theoretical_multiplier_mean':expected_multiplier(law),'resource_truncation_applied':False,
                   'initial_size_second_moment_finite':law['kind']!='pareto_floor' or law['shape']>2,
                   'initial_size_fourth_moment_finite':law['kind']!='pareto_floor' or law['shape']>4}
