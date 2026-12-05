"""Two latent branching regimes with an optional association to initial size."""
import importlib.util
from pathlib import Path
import numpy as np


class SimulationResourceLimit(RuntimeError):pass


def source_simulator():
    path=Path(__file__).resolve().parents[1]/'lineage_temporal/simulation.py'
    spec=importlib.util.spec_from_file_location('consistency_prior_branching',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def draw_design(n,design,association,rng):
    if type(n) is not int or n<1:raise ValueError('Positive clone count required')
    if association not in ('associated','independent'):raise ValueError('Unknown association mode')
    p=design['probability_high'];sizes=np.asarray(design['size_multipliers'],float)
    compositions=np.asarray(design['initial_compositions'],float);probs=np.asarray(design['initial_probabilities'],float)
    if not 0<p<1 or sizes.shape!=(2,) or not np.isfinite(sizes).all() or np.any(sizes<1) or np.any(sizes!=np.floor(sizes)) or np.any(sizes>2**20):
        raise ValueError('Two bounded positive integer size multipliers and nondegenerate probability required')
    if compositions.ndim!=2 or compositions.shape[1]!=2 or not np.isfinite(compositions).all() or np.any(compositions<0) or np.any(compositions!=np.floor(compositions)) or np.any(compositions>2**20):
        raise ValueError('Bounded integer initial compositions required')
    if probs.shape!=(len(compositions),) or not np.isfinite(probs).all() or np.any(probs<0) or not np.isclose(probs.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Normalized composition probabilities required')
    regime=(rng.random(n)<p).astype(np.int64)
    independent_size=(rng.random(n)<p).astype(np.int64)
    size_index=regime if association=='associated' else independent_size
    multiplier=sizes.astype(np.int64)[size_index]
    initial=compositions[rng.choice(len(compositions),size=n,p=probs)].astype(np.int64)*multiplier[:,None]
    return initial,regime,multiplier


def simulate_memory(n,design,association,capture,seed,limits):
    rng=np.random.default_rng(seed);source=source_simulator()
    initial,regime,multiplier=draw_design(n,design,association,rng)
    largest=int(initial.sum(axis=1).max())
    if largest>limits['max_cells_per_clone']:
        raise SimulationResourceLimit('Initial cells exceed resource bound; no clipping or resample')
    rates=design['regime_rates']
    if len(rates)!=2:raise ValueError('Two regime rate dictionaries required')
    for rate in rates:source.mean_generator(rate)
    q=np.asarray(capture,float);h=np.asarray(design['harvest'],float);interval=design['interval']
    if q.shape!=(2,2) or h.shape!=(2,) or not np.isfinite(q).all() or not np.isfinite(h).all() or np.any(q<=0) or np.any(q>1) or np.any(h<=0) or np.any(h>1) or not np.isfinite(interval) or interval<=0:
        raise ValueError('Positive two-time capture/harvest probabilities and interval required')
    arrays={'actual_0':initial.copy(),'regime':regime,'initial_multiplier':multiplier}
    removed=rng.binomial(initial,h[0]);arrays['removed_0']=removed
    arrays['observed_0']=rng.binomial(removed,q[0]);remaining=initial-removed
    late=np.zeros_like(remaining);events=0
    for clone in range(n):
        try:
            late[clone],number=source.advance(remaining[clone],interval,rates[int(regime[clone])],rng,
                max_events=limits['max_events_per_clone_interval'],max_cells=limits['max_cells_per_clone'])
        except RuntimeError as error:
            if str(error)!='Resource bound reached; refuse trajectory truncation':raise
            raise SimulationResourceLimit(str(error)) from error
        events+=number
    arrays['actual_1']=late;removed=rng.binomial(late,h[1]);arrays['removed_1']=removed
    arrays['observed_1']=rng.binomial(removed,q[1])
    return arrays,{'branching_events':events,'largest_initial_clone':largest,'initial_cells':int(initial.sum()),
        'high_regime_fraction':float(regime.mean()),'empirical_multiplier_mean':float(multiplier.mean()),
        'resource_truncation_applied':False,'association':association}
