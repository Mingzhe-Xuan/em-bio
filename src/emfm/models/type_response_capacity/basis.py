"""Equal-rank source-only spaces for shared versus type-dependent responses."""
import hashlib
import numpy as np


def response_bases(reference):
    reference=np.asarray(reference,float)
    if (reference.ndim!=3 or min(reference.shape)<2 or not np.isfinite(reference).all()
            or np.any(reference<=0) or not np.allclose(reference.sum(axis=0),1.,rtol=0,atol=1e-10)):
        raise ValueError('Positive normalized gene/type/training-donor tensor required')
    genes,types,donors=reference.shape
    clr=np.log(reference);clr-=clr.mean(axis=0,keepdims=True)
    mean=clr.mean(axis=2);residual=clr-mean[:,:,None]
    common=np.repeat(residual.mean(axis=1,keepdims=True),types,axis=1)
    permutations=np.stack([np.roll(np.arange(donors),k%donors) for k in range(types)])
    mismatched=np.stack([residual[:,k,permutations[k]] for k in range(types)],axis=1)
    candidates={'common_response':common,'type_specific_response':residual,'type_donor_mismatch':mismatched}
    spaces={};spectra={}
    for name,tensor in candidates.items():
        left,singular,_=np.linalg.svd(tensor.reshape(genes*types,donors)/np.sqrt(donors-1),full_matrices=False)
        tolerance=max(1e-12,float(np.max(singular,initial=0.))*1e-10)
        rank=int(np.sum(singular>tolerance))
        if rank>donors-1:raise FloatingPointError('Centered source rank exceeds donor degrees of freedom')
        spaces[name]=left[:,:rank]
        spectra[name]={'algebraic_rank':rank,'singular_values':singular,'rank_tolerance':tolerance}
    rank=min(s.shape[1] for s in spaces.values())
    bases={name:value[:,:rank] for name,value in spaces.items()}
    for basis in bases.values():
        if not np.allclose(basis.T@basis,np.eye(rank),rtol=0,atol=1e-10):raise FloatingPointError('Orthonormal equal-rank source basis required')
    return mean,bases,{'equal_rank':rank,'eligible_equal_rank_comparison':rank>0,'spectra':spectra,
        'training_donors':donors,'genes':genes,'types':types,'target_expression_used_to_learn_directions':False,
        'type_training_donor_permutations':permutations,'within_type_gene_covariance_preserved_by_column_permutation':True,
        'mismatch_is_not_a_single_global_donor_permutation':bool(any(not np.array_equal(p,permutations[0]) for p in permutations[1:])),
        'basis_SHA256_observed':{name:hashlib.sha256(np.asarray(basis,dtype='<f8').tobytes()).hexdigest() for name,basis in bases.items()},
        'rank_zero_is_not_padded_or_claimed_equal_capacity_success':True}
