"""General two-state independent-cell branching and serial destructive observation."""
import numpy as np


def mean_generator(rates):
    birth, death, switch = [np.asarray(rates[key], dtype=float) for key in ('birth', 'death', 'switch')]
    if any(v.shape != (2,) or not np.all(np.isfinite(v)) or np.any(v < 0) for v in (birth, death, switch)):
        raise ValueError('Two finite nonnegative rates required for each event')
    return np.array([[birth[0]-death[0]-switch[0], switch[1]],
                     [switch[0], birth[1]-death[1]-switch[1]]])


def advance(counts, interval, rates, rng, *, max_events=10000, max_cells=10000):
    mean_generator(rates)
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (2,) or not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError('Two finite nonnegative integer counts required')
    if not np.isfinite(interval) or interval < 0 or counts.sum() > max_cells:
        raise ValueError('Invalid interval or exceeded initial cell bound')
    counts = counts.astype(np.int64, copy=True)
    birth, death, switch = [np.asarray(rates[key], dtype=float) for key in ('birth', 'death', 'switch')]
    total_events = 0; elapsed = 0.
    while counts.sum():
        propensities = np.array([counts[0]*birth[0], counts[0]*death[0], counts[0]*switch[0],
                                counts[1]*birth[1], counts[1]*death[1], counts[1]*switch[1]])
        total = float(propensities.sum())
        if total == 0: break
        elapsed += float(rng.exponential(1/total))
        if elapsed >= interval: break
        total_events += 1
        if total_events > max_events or counts.sum() >= max_cells:
            raise RuntimeError('Resource bound reached; refuse trajectory truncation')
        event = int(np.searchsorted(np.cumsum(propensities), rng.random()*total, side='right'))
        state, kind = divmod(event, 3)
        if kind == 0: counts[state] += 1
        elif kind == 1: counts[state] -= 1
        else: counts[state] -= 1; counts[1-state] += 1
    return counts, total_events


def simulate_serial(n_clones, case, plan, seed):
    if type(n_clones) is not int or n_clones <= 0:
        raise ValueError('Positive integer clone count required')
    rng = np.random.default_rng(seed)
    compositions = np.asarray(plan['initial_compositions'], dtype=float)
    probabilities = np.asarray(plan['initial_probabilities'], dtype=float)
    if compositions.ndim != 2 or compositions.shape[1] != 2 or not np.all(np.isfinite(compositions)) or np.any(compositions < 0) or np.any(compositions != np.floor(compositions)):
        raise ValueError('Integer initial compositions required')
    if probabilities.shape != (len(compositions),) or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Normalized nonnegative probabilities required')
    q = np.asarray(case['capture'], dtype=float); h = np.asarray(plan['harvest'], dtype=float)
    if q.shape != (3, 2) or h.shape != (3,) or not np.all(np.isfinite(q)) or not np.all(np.isfinite(h)) or np.any(q <= 0) or np.any(q > 1) or np.any(h <= 0) or np.any(h > 1):
        raise ValueError('Positive capture/harvest probabilities required')
    counts = compositions[rng.choice(len(compositions), size=n_clones, p=probabilities)].astype(np.int64)
    arrays = {}; events = 0
    for time in range(3):
        arrays['actual_'+str(time)] = counts.copy()
        removed = rng.binomial(counts, h[time]); arrays['removed_'+str(time)] = removed
        arrays['observed_'+str(time)] = rng.binomial(removed, q[time])
        counts = counts-removed
        if time < 2:
            next_counts = np.zeros_like(counts)
            rates = case['rates'] if time == 0 else case.get('second_interval_rates', case['rates'])
            for clone in range(n_clones):
                next_counts[clone], n_events = advance(counts[clone], plan['intervals'][time], rates, rng)
                events += n_events
            counts = next_counts
    return arrays, {'branching_events': events}
