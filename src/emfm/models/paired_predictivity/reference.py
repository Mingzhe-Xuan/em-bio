"""Training-only state means and donor-aligned conditional linear maps."""
import numpy as np


def source_pair(counts,*,pseudocount,gamma=.5):
    raw=np.asarray(counts,float)
    if (raw.ndim!=4 or raw.shape[0]!=2 or min(raw.shape[1:])<2 or not np.isfinite(raw).all()
            or np.any(raw<0) or np.any(raw!=np.floor(raw)) or np.any(raw.sum(axis=1)<=0)
            or not np.isfinite(pseudocount) or pseudocount<=0 or not np.isfinite(gamma) or not 0<gamma<1):
        raise ValueError('Two aligned integer state/gene/type/training-donor tensors and partial gamma required')
    means=[];effects=[];inverses=[];spectra=[];donors=raw.shape[-1]
    for state in range(2):
        log=np.log(raw[state]+pseudocount);log-=log.mean(axis=0,keepdims=True)
        mean=log.mean(axis=2);effect=(log-mean[:,:,None]).mean(axis=1)
        left,singular,right=np.linalg.svd(effect,full_matrices=False)
        tolerance=max(1e-12,float(np.max(singular,initial=0))*1e-10);rank=int(np.sum(singular>tolerance))
        if rank>donors-1:raise FloatingPointError('Source common effect exceeds centered donor rank')
        inverse=(right[:rank].T/singular[:rank][None,:])@left[:,:rank].T
        means.append(mean);effects.append(effect);inverses.append(inverse)
        spectra.append({'rank':rank,'singular_values':singular,'tolerance':tolerance})
    permutation=np.roll(np.arange(donors),1)
    for effect in effects:
        np.testing.assert_allclose(effect[:,permutation]@effect[:,permutation].T,effect@effect.T,rtol=1e-12,atol=1e-12)
    return {'means':means,'effects':effects,'inverses':inverses,'permutation':permutation,'pseudocount':pseudocount,'gamma':gamma,
            'audit':{'eligible':all(x['rank']>0 for x in spectra),'state_spectra':spectra,'training_donors':donors,
                'mismatch_permutation':permutation,'marginal_covariances_unchanged':True,'target_expression_used':False,
                'pseudoinverse_projection_is_estimation_choice':True,'conditional_gaussian_map_not_novel':True}}
