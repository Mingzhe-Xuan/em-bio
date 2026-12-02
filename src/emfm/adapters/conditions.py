"""Numerical dose covariates without learning from query responses."""

from collections.abc import Mapping

import numpy as np


def _conditions(drugs, doses):
    drugs = np.asarray(drugs, dtype=object)
    doses = np.asarray(doses, dtype=float)
    if drugs.ndim != 1 or doses.ndim != 1 or len(drugs) != len(doses):
        raise ValueError("Drugs and doses must be matching one-dimensional arrays")
    if any(not isinstance(drug, str) or not drug.strip() for drug in drugs):
        raise ValueError("Drug names must be nonempty strings")
    if not np.all(np.isfinite(doses)) or np.any(doses < 0):
        raise ValueError("Doses must be finite and nonnegative")
    return drugs, doses


class DrugDoseFeatures:
    """Drug-specific polynomial blocks on a train-scaled log1p dose axis.

    The covariates are suitable for State ST's custom-featurization input.
    They are not compatible with an adapter that reduces covariates by argmax.
    Encoded doses have no assumed physical unit and are scaled within drug.
    """

    def __init__(self, degree=2):
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 0:
            raise ValueError("Degree must be a nonnegative integer")
        self.degree = degree

    def fit(self, drugs, doses):
        drugs, doses = _conditions(drugs, doses)
        if not len(drugs):
            raise ValueError("At least one training condition is required")
        self.drugs_ = tuple(sorted(set(drugs)))
        self.scales_ = {
            drug: max(float(np.log1p(doses[drugs == drug]).max()), 1.0)
            for drug in self.drugs_
        }
        return self

    def transform(self, drugs, doses):
        if not hasattr(self, "drugs_"):
            raise RuntimeError("Fit training conditions before encoding queries")
        drugs, doses = _conditions(drugs, doses)
        unknown = set(drugs) - set(self.drugs_)
        if unknown:
            raise ValueError(f"Unseen drugs require a different task adapter: {sorted(unknown)}")
        width = self.degree + 1
        features = np.zeros((len(drugs), width * len(self.drugs_)), dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            for index, drug in enumerate(self.drugs_):
                rows = drugs == drug
                t = np.log1p(doses[rows]) / self.scales_[drug]
                features[rows, index * width:(index + 1) * width] = np.column_stack(
                    [t**power for power in range(width)])
        if not np.all(np.isfinite(features)):
            raise ValueError("Dose features overflowed; reduce polynomial degree")
        return features

    def condition_map(self, labels, drugs, doses):
        labels = list(labels)
        features = self.transform(drugs, doses)
        if len(labels) != len(features):
            raise ValueError("Condition labels must match drug-dose rows")
        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("Condition labels must be nonempty strings")
        if len(set(labels)) != len(labels):
            raise ValueError("Condition labels must be unique")
        return {label: feature.copy() for label, feature in zip(labels, features)}


def require_condition_features(feature_map: Mapping, labels):
    """Fail before upstream loaders can substitute zero/control features.

    Returns feature width. This checks the actual requested subset; callers
    must pass all train/validation/query labels, not just training labels.
    """
    labels = tuple(labels)
    if not labels:
        raise ValueError("At least one required condition is needed")
    missing = set(labels) - set(feature_map)
    if missing:
        raise ValueError(f"Missing condition features: {sorted(missing)}")
    width = None
    for label in labels:
        vector = np.asarray(feature_map[label], dtype=float)
        if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector)):
            raise ValueError(f"Invalid numerical condition features for {label!r}")
        if width is None:
            width = vector.size
        elif vector.size != width:
            raise ValueError("Condition vectors must have the same feature width")
    return int(width)
