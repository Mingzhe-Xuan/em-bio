"""Oracle-only expression diagnostics; no target-type data in bias fitting."""
import hashlib
from time import perf_counter
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,log_expit,logsumexp


def split_cells(indices,*,seed,key):
    indices=np.asarray(indices)
    if indices.ndim!=1 or len(indices)<2 or indices.dtype.kind not in 'iu' or len(np.unique(indices))!=len(indices) or np.any(indices<0):raise ValueError('Distinct nonnegative cell indices and at least two cells required')
    value=int.from_bytes(hashlib.sha256((str(seed)+'|'+key).encode()).digest()[:8],'big')
    shuffled=np.random.default_rng(value).permutation(indices)
    return shuffled[:len(indices)//2],shuffled[len(indices)//2:]


def _validate(counts,expected):
    counts,expected=np.asarray(counts,float),np.asarray(expected,float)
    if counts.shape!=expected.shape or not np.isfinite(counts).all() or np.any(counts<0) or not np.isfinite(expected).all() or np.any(expected<=0):raise ValueError('Aligned nonnegative counts and positive expected anchor profiles required')
    return counts,expected


def _log_bias(counts,expected,pseudocount,shrinkage):
    if shrinkage=='additive_count':value=np.log(counts+pseudocount)-np.log(expected)
    elif shrinkage=='gamma_poisson':value=np.log(counts+pseudocount)-np.log(expected+pseudocount)
    else:raise ValueError('Explicit additive_count or gamma_poisson bias estimator required')
    if not np.isfinite(value).all():raise FloatingPointError('Finite bias estimate required')
    return value-value.mean()


def fit_pair_gene_bias(anchor_counts,anchor_expected,*,pseudocount,shrinkage='additive_count'):
    started=perf_counter();counts,expected=_validate(anchor_counts,anchor_expected)
    if counts.ndim!=2 or counts.shape[0]!=2 or min(counts.sum(axis=1))<=0 or not np.isfinite(pseudocount) or pseudocount<0 or np.any(counts.sum(axis=0)+pseudocount<=0):raise ValueError('Two positive-total anchor conditions and positive smoothed gene totals required')
    total=counts.sum(axis=0);target=counts[1].sum();offset=np.log(expected[1])-np.log(expected[0]);evaluations=0
    def equation(delta):
        nonlocal evaluations
        evaluations+=1
        return float(total@expit(delta+offset)-target)
    lower,upper=-64.,64.
    for _ in range(8):
        if equation(lower)<0<equation(upper):break
        lower*=2;upper*=2
    else:raise RuntimeError('Conditional exposure root could not be bracketed')
    delta=brentq(equation,lower,upper,xtol=1e-12,rtol=1e-14)
    log_expected=logsumexp(np.stack([np.log(expected[0]),delta+np.log(expected[1])]),axis=0)
    if shrinkage=='gamma_poisson':log_expected+=np.log(total.sum())-logsumexp(log_expected)
    # A shared multiplicative exposure is a gauge; target profiles use only relative gene bias.
    log_bias=_log_bias(total,np.exp(log_expected),pseudocount,shrinkage)
    score=-float(counts[1]@log_expit(delta+offset)+counts[0]@log_expit(-delta-offset))/counts.sum()
    return {'relative_log_exposure':float(delta),'log_bias':log_bias,'converged':abs(equation(delta))/counts.sum()<1e-10,
            'status':'conditional_exposure_root','negative_log_score_per_read':score,'equation_evaluations':evaluations,
            'seconds':perf_counter()-started,'postfit_pseudocount_smoothing':pseudocount,'bias_estimator':shrinkage,'target_type_observations_used':False}


def single_state_log_bias(anchor_counts,anchor_expected,*,pseudocount,shrinkage='additive_count'):
    counts,expected=_validate(anchor_counts,anchor_expected)
    if counts.ndim!=1 or counts.sum()<=0 or not np.isfinite(pseudocount) or pseudocount<0 or np.any(counts+pseudocount<=0):raise ValueError('Positive-total one-state anchor and positive smoothed genes required')
    if shrinkage=='gamma_poisson':expected=expected*(counts.sum()/expected.sum())
    return _log_bias(counts,expected,pseudocount,shrinkage)


def biased_profile(reference,log_bias):
    reference,log_bias=np.asarray(reference,float),np.asarray(log_bias,float)
    if reference.ndim!=1 or reference.shape!=log_bias.shape or not np.isfinite(reference).all() or np.any(reference<=0) or not np.isfinite(log_bias).all():raise ValueError('Aligned positive target reference and finite log bias required')
    value=np.log(reference)+log_bias
    return np.exp(value-logsumexp(value))
