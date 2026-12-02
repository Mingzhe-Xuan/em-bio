"""Empirical distribution baselines that retain observed heterogeneity."""

import numpy as np


class EmpiricalDose:
    def __init__(self, interpolate=True):
        self.interpolate = bool(interpolate)

    def fit(self, doses, target):
        doses = np.asarray(doses, dtype=float)
        target = np.asarray(target, dtype=float)
        if target.ndim != 2 or len(target) != len(doses) or len(doses) == 0:
            raise ValueError("Invalid empirical training arrays")
        self.levels_ = np.unique(doses)
        self.groups_ = [target[doses == level].copy() for level in self.levels_]
        self.means_ = np.stack([group.mean(axis=0) for group in self.groups_])
        return self

    def _weights(self, dose):
        locations = np.log1p(self.levels_)
        location = np.log1p(float(dose))
        if not np.isfinite(location) or dose < 0:
            raise ValueError("Invalid prediction dose")
        if not self.interpolate:
            index = int(np.argmin(abs(locations - location)))
            return [(index, 1.)]
        upper = int(np.searchsorted(locations, location, side="left"))
        if upper == 0:
            return [(0, 1.)]
        if upper == len(locations):
            return [(len(locations) - 1, 1.)]
        lower = upper - 1
        weight = float((location - locations[lower]) / (locations[upper] - locations[lower]))
        return [(lower, 1 - weight), (upper, weight)]

    def mean(self, doses):
        return np.stack([sum(weight * self.means_[index] for index, weight in self._weights(dose))
                         for dose in doses])

    def sample(self, dose, count, seed=0):
        rng = np.random.default_rng(seed)
        choices = self._weights(dose)
        selected = rng.choice(len(choices), size=count, p=[weight for _, weight in choices])
        output = np.empty((count, self.means_.shape[1]))
        for choice, (index, _) in enumerate(choices):
            mask = selected == choice
            group = self.groups_[index]
            output[mask] = group[rng.integers(0, len(group), size=int(mask.sum()))]
        return output
