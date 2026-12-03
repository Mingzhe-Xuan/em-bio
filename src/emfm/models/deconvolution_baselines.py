"""Training-label calibration and supervised simplex readout controls."""

import numpy as np


def project_simplex(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('Finite matrix of readout scores required')
    ordered = np.sort(values,axis=1)[:,::-1]
    adjusted = np.cumsum(ordered,axis=1) - 1
    rank = np.sum(ordered - adjusted/np.arange(1,values.shape[1]+1) > 0,axis=1)
    threshold = adjusted[np.arange(len(values)),rank-1]/rank
    return np.maximum(values-threshold[:,None],0)


def fraction_mse(predicted, nominal, groups):
    predicted, nominal, groups = np.asarray(predicted), np.asarray(nominal), np.asarray(groups)
    if (predicted.shape != nominal.shape or predicted.ndim != 2 or len(groups) != len(predicted)
            or len(groups) == 0 or not np.isfinite(predicted).all() or not np.isfinite(nominal).all()):
        raise ValueError('Complete aligned predictions, nominal labels and composition groups required')
    return float(np.mean([np.mean((predicted[groups==g]-nominal[groups==g])**2) for g in np.unique(groups)]))


def source_yield_calibration(read_shares, nominal, floor):
    shares, labels = np.asarray(read_shares,dtype=float), np.asarray(nominal,dtype=float)
    if (shares.ndim != 2 or shares.shape != labels.shape or len(shares) == 0
            or not np.isfinite(shares).all() or np.any(shares < 0)
            or not np.allclose(shares.sum(axis=1),1,rtol=0,atol=1e-8)
            or not np.isfinite(labels).all() or np.any(labels <= 0)
            or not np.allclose(labels.sum(axis=1),1,rtol=0,atol=1e-8)
            or not np.allclose(labels,labels[0],rtol=0,atol=1e-12)
            or not np.isfinite(floor) or floor <= 0):
        raise ValueError('Complete shared known composition and simplex calibration predictions required')
    mean = shares.mean(axis=0)
    return {'relative_source_yields':np.maximum(mean,floor)/labels[0],
            'mean_calibration_read_shares':mean, 'floored_components':np.flatnonzero(mean<floor).tolist(),
            'calibration_wells':len(shares), 'scope':'Correction learned from nominal training labels; independent mass calibration not established'}


def log_library_counts(counts):
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(totals <= 0) or not np.isfinite(totals).all():
        raise ValueError('Positive finite human library counts required')
    normalized = counts.multiply(10000/totals[:,None]) if hasattr(counts,'multiply') else counts*(10000/totals[:,None])
    values = normalized.toarray() if hasattr(normalized,'toarray') else np.asarray(normalized)
    return np.log1p(values)


def fit_ridge_path(features, labels, alphas):
    x, y = np.asarray(features,dtype=float), np.asarray(labels,dtype=float)
    alphas = np.asarray(alphas,dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all() or alphas.ndim != 1
            or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas <= 0)):
        raise ValueError('Complete supervised training rows and positive ridge penalties required')
    mean, scale, target_mean = x.mean(axis=0), x.std(axis=0), y.mean(axis=0)
    scale[scale==0] = 1
    z = (x-mean)/scale
    eigenvalues, eigenvectors = np.linalg.eigh(z@z.T)
    if eigenvalues.min() < -1e-7*max(1,eigenvalues.max()):
        raise FloatingPointError('Training ridge Gram matrix is not numerically PSD')
    eigenvalues = np.maximum(eigenvalues,0)
    targets = eigenvectors.T@(y-target_mean)
    output = []
    for alpha in alphas:
        coefficients = z.T@(eigenvectors@(targets/(eigenvalues[:,None]+alpha)))
        output.append({'alpha':float(alpha),'feature_mean':mean.copy(),'feature_scale':scale.copy(),
                       'target_mean':target_mean.copy(),'coefficients':coefficients})
    return output


def predict_ridge(features, model):
    features = np.asarray(features,dtype=float)
    values = ((features-model['feature_mean'])/model['feature_scale'])@model['coefficients'] + model['target_mean']
    return project_simplex(values)
