"""Training-only feature selection and a fixed continuous evaluation space."""

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA


def log_normalize(counts):
    counts = sparse.csr_matrix(counts, dtype=np.float32)
    library = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(library <= 0) or np.any(counts.data < 0) or not np.isfinite(counts.data).all():
        raise ValueError("Counts must be finite, nonnegative, and have positive library sizes")
    normalized = counts.multiply((1e4 / library)[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized


class TrainingRepresentation:
    def __init__(self, genes=1000, dimensions=10, seed=0, min_detected=10):
        self.genes = int(genes)
        self.dimensions = int(dimensions)
        self.seed = int(seed)
        self.min_detected = int(min_detected)

    def fit(self, training_counts):
        normalized = log_normalize(training_counts)
        mean = np.asarray(normalized.mean(axis=0)).ravel()
        second = np.asarray(normalized.power(2).mean(axis=0)).ravel()
        variance = np.maximum(second - mean**2, 0)
        eligible = np.asarray(normalized.getnnz(axis=0)).ravel() >= self.min_detected
        eligible &= variance > 1e-8
        candidates = np.flatnonzero(eligible)
        if len(candidates) < 1 or normalized.shape[0] < 2:
            raise ValueError("Insufficient variable training features or cells")
        chosen = candidates[np.argsort(variance[candidates], kind="stable")[-self.genes:]]
        self.feature_indices_ = np.sort(chosen)
        features = normalized[:, self.feature_indices_].toarray()
        dimensions = min(self.dimensions, len(self.feature_indices_), len(features) - 1)
        self.pca_ = PCA(n_components=dimensions, svd_solver="randomized", whiten=True,
                        random_state=self.seed).fit(features)
        return self

    def features(self, counts):
        return log_normalize(counts)[:, self.feature_indices_].toarray()

    def transform(self, counts):
        return self.pca_.transform(self.features(counts))

    def inverse(self, values):
        return self.pca_.inverse_transform(values)
