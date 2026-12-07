"""Model-layer copy of the audited bound; legacy evaluation implementation retained."""
import numpy as np


def sharp_coordinate_bound(blocks):
    audits=[]
    for q in blocks:
        q=np.asarray(q,float)
        if q.ndim!=2 or min(q.shape)<1 or not np.isfinite(q).all():raise ValueError('Finite nonempty basis blocks required')
        rows,columns=q.shape;eps=np.finfo(float).eps;t=2*rows*eps
        if t>=.01:raise ValueError('Basis too large for audited dot-product roundoff bound')
        gram=q.T@q;gamma=t/(1-t)
        entry_error=gamma*float(np.max(np.diag(gram)))/(1-gamma)
        gersh=float(np.min(np.diag(gram)-(np.abs(gram).sum(axis=1)-np.abs(np.diag(gram)))))
        arithmetic=16*eps*columns**2*max(1.,float(np.max(np.abs(gram))))
        lower=gersh-columns*entry_error-arithmetic
        if not np.isfinite(lower) or lower<=0:raise ValueError('Positive audited Gram eigenvalue lower bound required')
        audits.append({'rows':rows,'columns':columns,'gershgorin_lower_bound':gersh,'dot_entry_error_bound':entry_error,
            'arithmetic_margin':arithmetic,'gram_eigenvalue_lower_bound':lower})
    if not audits:raise ValueError('At least one type basis required')
    lower=min(a['gram_eigenvalue_lower_bound'] for a in audits)
    return {'coefficient_norm_bound':float(1/np.sqrt(lower)),'gram_eigenvalue_lower_bound':lower,'blocks':audits,
        'proof':'nonnegative type contributions have total L1 mass one; coordinate squared norm <= contribution squared norm / Gram eigenvalue lower bound'}
