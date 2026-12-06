"""Count-weighted common covariance with variance and direction controls."""
import numpy as np


def count_context_bases(source_fit,log_basis,*,sign_seed):
    if not source_fit['converged']:raise ValueError('Certified source count fit required; no fallback context')
    common=np.asarray(source_fit['common_log_gene_effect'],float);log_basis=np.asarray(log_basis,float)
    if common.ndim!=2 or common.shape[1]<2 or log_basis.ndim!=2 or log_basis.shape[0]!=common.shape[0] or not np.isfinite(common).all() or not np.isfinite(log_basis).all():
        raise ValueError('Aligned finite source common effects and original log basis required')
    left,singular,_=np.linalg.svd(common/np.sqrt(common.shape[1]-1),full_matrices=False)
    tolerance=max(1e-12,float(np.max(singular,initial=0.))*1e-10);positive=int(np.sum(singular>tolerance))
    if positive>common.shape[1]-1:raise FloatingPointError('Centered count-source context rank exceeded donor degrees of freedom')
    rank=min(positive,log_basis.shape[1]);basis=left[:,:rank]*singular[:rank][None,:]
    old_norm=np.linalg.norm(log_basis[:,:rank],axis=0)
    if np.any(old_norm<=0):raise ValueError('Nonzero original log directions required')
    old_directions=log_basis[:,:rank]/old_norm[None,:]
    if not np.allclose(old_directions.T@old_directions,np.eye(rank),rtol=0,atol=1e-10):raise ValueError('Original log covariance directions must be orthogonal')
    spectrum_control=old_directions*singular[:rank][None,:]
    signs=np.random.default_rng(sign_seed).choice([-1.,1.],size=common.shape[0]);sign=signs[:,None]*basis
    if not np.array_equal(np.sum(sign**2,axis=1),np.sum(basis**2,axis=1)):raise AssertionError('Own-sign gene variances changed')
    np.testing.assert_allclose(spectrum_control.T@spectrum_control,basis.T@basis,rtol=1e-10,atol=1e-10)
    return {'count':basis,'own_sign':sign,'log_directions_count_spectrum':spectrum_control},{'rank':rank,'source_positive_rank':positive,
        'old_log_rank':log_basis.shape[1],'retained_source_covariance_eigenvalues':singular[:rank]**2,'source_rank_tolerance':tolerance,
        'own_sign_exact_raw_row_variance':True,'old_directions_control_same_raw_spectrum':True,
        'post_template_normalization_variance_equivalence_not_claimed':True,'target_expression_used':False}
