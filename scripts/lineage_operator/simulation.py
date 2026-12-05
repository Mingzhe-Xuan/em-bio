"""Small constant-rate two-state branching simulator for Slurm experiments."""
import numpy as np


def advance_clone(counts, delta, birth, death, switch, rng, *, max_events=10000, max_cells=10000):
    counts = np.array(counts, dtype=float, copy=True)
    if counts.shape != (2,) or not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError('Two nonnegative state counts required')
    if counts.sum() > max_cells or max_events <= 0 or max_cells <= 0:
        raise ValueError('Invalid or exceeded simulation resource bounds')
    counts = counts.astype(np.int64)
    if min(delta, birth, death, switch) < 0 or not np.all(np.isfinite([delta, birth, death, switch])):
        raise ValueError('Finite nonnegative time/rates required')
    clock = 0.; events = 0; per_cell = birth+death+switch
    while counts.sum() and per_cell:
        total = int(counts.sum())
        clock += float(rng.exponential(1/(total*per_cell)))
        if clock >= delta:
            break
        events += 1
        if events > max_events or total > max_cells:
            raise RuntimeError('Branching simulation resource bound reached; no truncation allowed')
        state = int(rng.random() >= counts[0]/total)
        event = float(rng.random()*per_cell)
        if event < birth:
            counts[state] += 1
        elif event < birth+death:
            counts[state] -= 1
        else:
            counts[state] -= 1; counts[1-state] += 1
    return counts, events


def simulate_observed_clones(n_clones, case, plan, seed):
    rng = np.random.default_rng(seed)
    if n_clones <= 0:
        raise ValueError('Positive clone count required')
    initial = np.zeros((n_clones, 2), dtype=np.int64)
    a = rng.random(n_clones) < plan['initial_A_clone_probability']
    size_a, size_b = case.get('initial_sizes', plan['initial_sizes'])
    initial[a, 0] = size_a; initial[~a, 1] = size_b
    removed = rng.binomial(initial, plan['early_harvest'])
    remaining = initial-removed
    early_q = np.broadcast_to(np.asarray(case['early_capture'], dtype=float), initial.shape).copy()
    late_q = np.broadcast_to(np.asarray(case['late_capture'], dtype=float), initial.shape).copy()
    if case.get('shared_clone_capture', False):
        modifier = np.where(rng.random(n_clones) < .5, 1., .2)
        early_q *= modifier[:, None]; late_q *= modifier[:, None]
    early = rng.binomial(removed, early_q)
    late_actual = np.zeros_like(initial); events = 0
    for clone in range(n_clones):
        late_actual[clone], count = advance_clone(remaining[clone], plan['delta'], plan['birth'],
                    plan['death'], plan['switch'], rng)
        events += count
    late = rng.binomial(late_actual, plan['late_harvest']*late_q)
    return {'initial': initial, 'removed': removed, 'early': early, 'remaining': remaining,
            'late_actual': late_actual, 'late': late}, {'branching_events': events}
