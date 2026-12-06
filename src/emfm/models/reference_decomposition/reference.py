"""Factor shared training-donor gene changes out of type-specific templates."""
import numpy as np
from scipy.special import softmax


def decompose_reference(reference):
    reference=np.asarray(reference,float)
    if reference.ndim!=3 or min(reference.shape)<2 or not np.isfinite(reference).all() or np.any(reference<=0) or not np.allclose(reference.sum(axis=0),1.,rtol=0,atol=1e-10):raise ValueError('Positive normalized gene/type/training-donor tensor required')
    residual=np.log(reference);residual-=residual.mean(axis=2,keepdims=True);residual-=residual.mean(axis=0,keepdims=True)
    common=residual.mean(axis=1);permutation=np.roll(np.arange(reference.shape[2]),1)
    matched=softmax(np.log(reference)-common[:,None,:],axis=0)
    mismatched=softmax(np.log(reference)-common[:,None,permutation],axis=0)
    return {'raw':reference.copy(),'residual':matched,'mismatched':mismatched}, {
        'common_log_deviation':common,'mismatch_training_donor_permutation':permutation,
        'mismatch_is_derangement':bool(np.all(permutation!=np.arange(reference.shape[2]))),
        'common_component_counted_once_is_hypothesis':True,'target_expression_used':False,
        'raw_reference_preserved':True,'context_basis_must_be_learned_from_raw_reference':True}
