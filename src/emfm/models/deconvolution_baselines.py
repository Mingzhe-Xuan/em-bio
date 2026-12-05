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


def fit_ridge_path(features, labels, alphas, *, scale_floor=None):
    x, y = np.asarray(features,dtype=float), np.asarray(labels,dtype=float)
    alphas = np.asarray(alphas,dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all() or alphas.ndim != 1
            or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas <= 0)):
        raise ValueError('Complete supervised training rows and positive ridge penalties required')
    mean, scale, target_mean = x.mean(axis=0), x.std(axis=0), y.mean(axis=0)
    if scale_floor is None:scale[scale==0] = 1
    elif not np.isfinite(scale_floor) or scale_floor<=0:raise ValueError('Positive finite feature scale floor required')
    else:scale=np.maximum(scale,scale_floor)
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


def reference_embedding_weights(queries, references, solver):
    """Decode a shared native coordinate system without expression-specific assumptions."""
    from scipy.optimize import minimize, nnls
    from time import perf_counter

    x, a = np.asarray(queries,dtype=float), np.asarray(references,dtype=float)
    if (x.ndim != 2 or a.ndim != 2 or a.shape[0] != 3 or a.shape[1] != x.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(a).all() or solver not in ('nnls','simplex_lsq')):
        raise ValueError('Aligned finite native queries and three reference vectors required')
    started = perf_counter();weights = [];diagnostics = []
    for row in x:
        if solver == 'nnls':
            w,residual = nnls(a.T,row,maxiter=1000);degenerate = bool(w.sum() <= 0)
            w = w/w.sum() if not degenerate else np.full(3,1/3)
            trace = {'converged':True,'degenerate_uniform_fallback':degenerate,'residual_l2':float(residual)}
        else:
            gram = a@a.T;cross = a@row
            result = minimize(lambda w: .5*float(w@gram@w)-float(cross@w),np.full(3,1/3),
                jac=lambda w:gram@w-cross,method='SLSQP',bounds=[(0,1)]*3,
                constraints=[{'type':'eq','fun':lambda w:float(w.sum()-1),'jac':lambda w:np.ones(3)}],
                options={'maxiter':1000,'ftol':1e-12})
            w = project_simplex(result.x[None,:])[0]
            trace = {'converged':bool(result.success),'iterations':int(result.nit),'message':str(result.message)}
        weights.append(w);diagnostics.append(trace)
    return np.asarray(weights), {'solver':solver,'seconds':perf_counter()-started,'fits':diagnostics}


def _rbf_matrix(left, right, bandwidth):
    distances=np.sum(left*left,axis=1)[:,None]+np.sum(right*right,axis=1)[None,:]-2*left@right.T
    return np.exp(-np.maximum(distances,0)/(2*left.shape[1]*bandwidth**2))


def fit_rbf_path(features, labels, alphas, bandwidths, *, scale_floor=None):
    """Centered kernel ridge with a free intercept and training-only feature scales."""
    x,y=np.asarray(features,dtype=float),np.asarray(labels,dtype=float)
    alphas,bandwidths=np.asarray(alphas,dtype=float),np.asarray(bandwidths,dtype=float)
    if (x.ndim!=2 or not x.shape[1] or y.ndim!=2 or len(x)!=len(y) or len(x)<2
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or alphas.ndim!=1 or bandwidths.ndim!=1 or not len(alphas) or not len(bandwidths)
            or not np.isfinite(alphas).all() or not np.isfinite(bandwidths).all()
            or np.any(alphas<=0) or np.any(bandwidths<=0)):
        raise ValueError('Finite supervised rows and positive kernel penalties/bandwidths required')
    mean,scale,target_mean=x.mean(axis=0),x.std(axis=0),y.mean(axis=0)
    if scale_floor is None:scale[scale==0]=1
    elif not np.isfinite(scale_floor) or scale_floor<=0:raise ValueError('Positive finite feature scale floor required')
    else:scale=np.maximum(scale,scale_floor)
    z=(x-mean)/scale;models=[]
    for bandwidth in bandwidths:
        kernel=_rbf_matrix(z,z,bandwidth);columns=kernel.mean(axis=0);grand=float(kernel.mean())
        centered=kernel-columns[None,:]-columns[:,None]+grand
        eigenvalues,eigenvectors=np.linalg.eigh(centered)
        if eigenvalues.min() < -1e-7*max(1,eigenvalues.max()):
            raise FloatingPointError('Centered RBF training kernel is not numerically PSD')
        eigenvalues=np.maximum(eigenvalues,0);targets=eigenvectors.T@(y-target_mean)
        for alpha in alphas:
            coefficients=eigenvectors@(targets/(eigenvalues[:,None]+alpha))
            models.append({'alpha':float(alpha),'bandwidth':float(bandwidth),
                'feature_mean':mean,'feature_scale':scale,'target_mean':target_mean,
                'training_features_standardized':z,'kernel_column_mean':columns,'kernel_grand_mean':grand,
                'coefficients':coefficients})
    return models


def predict_rbf(features, model):
    x=np.asarray(features,dtype=float)
    if x.ndim!=2 or x.shape[1]!=len(model['feature_mean']) or not np.isfinite(x).all():
        raise ValueError('Finite features aligned with the training kernel required')
    z=(x-model['feature_mean'])/model['feature_scale']
    kernel=_rbf_matrix(z,model['training_features_standardized'],model['bandwidth'])
    centered=kernel-kernel.mean(axis=1)[:,None]-model['kernel_column_mean'][None,:]+model['kernel_grand_mean']
    return project_simplex(centered@model['coefficients']+model['target_mean'])
