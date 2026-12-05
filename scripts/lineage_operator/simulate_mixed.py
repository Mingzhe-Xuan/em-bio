"""Optional mixed-state initial clones; the original pure-clone simulator is unchanged."""
import numpy as np
from simulation import advance_clone


def simulate_mixed_clones(n_clones, case, plan, seed):
    rng = np.random.default_rng(seed)
    states = np.asarray(plan['initial_compositions'], dtype=float)
    probabilities = np.asarray(plan['initial_probabilities'], dtype=float)
    if states.ndim != 2 or states.shape[1] != 2 or not np.all(np.isfinite(states)) or np.any(states < 0) or np.any(states != np.floor(states)):
        raise ValueError('Valid two-state initial compositions required')
    if probabilities.shape != (len(states),) or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Normalized initial probabilities required')
    initial = states[rng.choice(len(states), size=n_clones, p=probabilities)].astype(np.int64)
    removed = rng.binomial(initial, plan['early_harvest']); remaining = initial-removed
    early = rng.binomial(removed, np.asarray(case['early_capture']))
    late_actual = np.zeros_like(initial); events = 0
    for clone in range(n_clones):
        late_actual[clone], count = advance_clone(remaining[clone], plan['delta'], plan['birth'], plan['death'], plan['switch'], rng)
        events += count
    late = rng.binomial(late_actual, plan['late_harvest']*np.asarray(case['late_capture']))
    return {'initial': initial, 'removed': removed, 'remaining': remaining,
            'early': early, 'late_actual': late_actual, 'late': late}, {'branching_events': events}
