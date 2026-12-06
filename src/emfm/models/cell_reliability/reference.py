"""Thin-matrix covariance estimation; no target expression is used."""
import numpy as np


def common_effect(counts,*,pseudocount):
    x=np.asarray(counts,float)
    if (x.ndim!=3 or min(x.shape)<2 or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.floor(x))
            or np.any(x.sum(axis=0)<=0) or not np.isfinite(pseudocount) or pseudocount<=0):
        raise ValueError('Positive-library integer gene/type/donor counts and pseudocount required')
    log=np.log(x+pseudocount);log-=log.mean(axis=2,keepdims=True);log-=log.mean(axis=0,keepdims=True)
    return log.mean(axis=1)


def _spectrum(a,b,*,within=False):
    donors=a.shape[1];factor=np.concatenate([a,b],axis=1)/np.sqrt(2*(donors-1))
    q,r=np.linalg.qr(factor,mode='reduced')
    matrix=r@r.T if within else r[:,:donors]@r[:,donors:].T+r[:,donors:]@r[:,:donors].T
    values,vectors=np.linalg.eigh((matrix+matrix.T)/2);order=np.argsort(values)[::-1];values=values[order];vectors=q@vectors[:,order]
    tolerance=max(1e-12,float(np.max(np.abs(values),initial=0))*1e-10)
    positive=values>tolerance
    return values[positive],vectors[:,positive],{'positive_eigenvalues':values[positive],'positive_rank':int(positive.sum()),
        'negative_eigenvalue_mass':float(-values[values< -tolerance].sum()),'negative_eigenvalue_count':int(np.sum(values< -tolerance)),
        'spectral_tolerance':tolerance,'thin_dimension':matrix.shape[0]}


def cross_half_bases(a,b,old_basis,*,sign_seed):
    a,b,old=[np.asarray(v,float) for v in (a,b,old_basis)]
    if (a.ndim!=2 or a.shape!=b.shape or min(a.shape)<2 or old.ndim!=2 or old.shape[0]!=a.shape[0]
            or not all(np.isfinite(v).all() for v in (a,b,old))
            or not all(np.allclose(v.mean(axis=0),0.,rtol=0,atol=1e-10) and np.allclose(v.mean(axis=1),0.,rtol=0,atol=1e-10) for v in (a,b))):
        raise ValueError('Aligned gene/donor-centered common effects and original source basis required')
    values,directions,audit=_spectrum(a,b);within_values,within_directions,within_audit=_spectrum(a,b,within=True)
    _,_,mismatch_audit=_spectrum(a,np.roll(b,1,axis=1))
    if len(values)>a.shape[1]-1:raise FloatingPointError('Cross-half positive rank exceeds centered donor rank')
    rank=min(len(values),old.shape[1],len(within_values));scale=np.sqrt(values[:rank]);basis=directions[:,:rank]*scale[None,:]
    norms=np.linalg.norm(old[:,:rank],axis=0)
    if np.any(norms<=0):raise ValueError('Nonzero original source directions required')
    old_directions=old[:,:rank]/norms[None,:]
    if not np.allclose(old_directions.T@old_directions,np.eye(rank),rtol=0,atol=1e-10):raise ValueError('Orthogonal original source directions required')
    signs=np.random.default_rng(sign_seed).choice([-1.,1.],size=a.shape[0]);signed=signs[:,None]*basis
    choices={'cross':basis,'own_sign':signed,'old_directions_cross_spectrum':old_directions*scale[None,:],
             'within_directions_cross_spectrum':within_directions[:,:rank]*scale[None,:]}
    for value in choices.values():np.testing.assert_allclose(value.T@value,basis.T@basis,rtol=1e-10,atol=1e-10)
    if not np.array_equal(np.sum(signed**2,axis=1),np.sum(basis**2,axis=1)):raise AssertionError('Own-sign raw gene variance changed')
    return choices,{'eligible':rank>0,'status':'positive_cross_half_directions' if rank>0 else 'no_positive_reproducible_direction',
        'rank':rank,'cross_half_spectrum':audit,'within_half_spectrum':within_audit,'cyclic_donor_mismatch_spectrum_diagnostic_only':mismatch_audit,
        'old_source_rank':old.shape[1],'own_sign_exact_raw_row_variance':True,'all_controls_same_raw_spectrum':True,
        'negative_spectrum_clipping_is_estimation_choice':True,'positive_eigenvalues_are_not_significance_certificates':True,
        'independent_half_errors_zero_mean_is_assumption':True,'log_smoothing_bias_removed_not_claimed':True,'target_expression_used':False}
