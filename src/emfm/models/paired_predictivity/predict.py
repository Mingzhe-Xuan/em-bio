"""Oracle input-state type profiles; validation-state counts are not accepted."""
import numpy as np
from scipy.special import softmax


def predict_profiles(source,input_state,input_counts):
    x=np.asarray(input_counts,float)
    if (type(input_state) is not int or input_state not in (0,1) or x.shape!=source['means'][input_state].shape
            or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.floor(x)) or np.any(x.sum(axis=0)<=0)):
        raise ValueError('Aligned positive-library oracle input-state type counts required')
    clr=np.log(x+source['pseudocount']);clr-=clr.mean(axis=0,keepdims=True)
    common=(clr-source['means'][input_state]).mean(axis=1);other=1-input_state
    predicted={'no_coupling':np.zeros_like(common),'stable_copy':common,'stable_half':source['gamma']*common}
    if source['audit']['eligible']:
        coefficients=source['inverses'][input_state]@common;opposite=source['effects'][other]
        predicted['paired_half']=source['gamma']*(opposite@coefficients)
        # Reverse conditioning must use the inverse permutation of the same joint covariance.
        permutation=source['permutation'] if input_state==0 else np.argsort(source['permutation'])
        predicted['mismatch_half']=source['gamma']*(opposite[:,permutation]@coefficients)
    probabilities={name:softmax(source['means'][other]+value[:,None],axis=0) for name,value in predicted.items()}
    return probabilities,{'oracle_input_common':common,**predicted}
