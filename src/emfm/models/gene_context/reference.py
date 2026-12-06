"""Training-only common gene variation; within-type covariance is an ablation."""
import numpy as np


def context_bases(reference,*,sign_seed):
    reference=np.asarray(reference,float)
    if (reference.ndim!=3 or reference.shape[1]<2 or reference.shape[2]<2 or not np.isfinite(reference).all()
            or np.any(reference<=0) or not np.allclose(reference.sum(axis=0),1.,rtol=0,atol=1e-10)):
        raise ValueError('Positive normalized gene/type/training-donor references with at least two types/donors required')
    genes,types,donors=reference.shape
    residual=np.log(reference);residual-=residual.mean(axis=2,keepdims=True);residual-=residual.mean(axis=0,keepdims=True)
    common=residual.mean(axis=1)
    mean_cov=common@common.T/(donors-1)
    within=sum(residual[:,k,:]@residual[:,k,:].T for k in range(types))/(donors-1)
    cross=(types**2*mean_cov-within)/(types*(types-1))
    result={};audit={}
    for name,covariance in [('mean_log_covariance',mean_cov),('cross_type_covariance',cross)]:
        values,vectors=np.linalg.eigh((covariance+covariance.T)/2)
        tolerance=max(1e-12,float(np.max(np.abs(values),initial=0.))*1e-10)
        selected=np.flatnonzero(values>tolerance)[::-1]
        if len(selected)>donors-1:raise FloatingPointError('Positive cross-type covariance rank exceeded training common-effect rank')
        basis=vectors[:,selected]*np.sqrt(values[selected])[None,:]
        result[name]=basis
        audit[name]={'positive_rank':len(selected),'positive_eigenvalues':values[selected],
                     'negative_eigenvalue_count':int(np.sum(values < -tolerance)),
                     'negative_eigenvalue_mass':float(-values[values< -tolerance].sum()),'spectral_tolerance':tolerance}
    signs=np.random.default_rng(sign_seed).choice([-1.,1.],size=genes)
    result['cross_type_gene_sign_control']=signs[:,None]*result['cross_type_covariance']
    if not np.array_equal(np.sum(result['cross_type_gene_sign_control']**2,axis=1),np.sum(result['cross_type_covariance']**2,axis=1)):
        raise AssertionError('Gene-wise nuisance variance changed under sign control')
    result['fixed']=np.empty((genes,0))
    return result,{'training_donors':donors,'types':types,'target_observations_used':False,
        'cross_type_noise_independence_is_assumption':True,'negative_spectrum_clipped_is_estimation_choice':True,
        'cross_type_signed_variance_control_exact':True,'spectrum':audit}
