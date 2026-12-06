"""Training-half reference profiles; no validation counts are accepted."""
import numpy as np
from scipy.special import softmax


def closed_form_profiles(counts,*,pseudocount):
    raw=np.asarray(counts,float)
    if (raw.ndim!=3 or min(raw.shape)<2 or not np.isfinite(raw).all() or np.any(raw<0)
            or np.any(raw!=np.floor(raw)) or np.any(raw.sum(axis=0)<=0)
            or not np.isfinite(pseudocount) or pseudocount<=0):
        raise ValueError('Positive-library integer gene/type/donor training counts and positive pseudocount required')
    log=np.log(raw+pseudocount);log-=np.logaddexp.reduce(log,axis=0,keepdims=True)
    baseline=log.mean(axis=2,keepdims=True)
    common=(log-baseline).mean(axis=1,keepdims=True)
    return {'saturated':np.exp(log),'log_common':softmax(baseline+common,axis=0)}
