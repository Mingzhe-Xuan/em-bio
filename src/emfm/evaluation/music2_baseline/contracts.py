"""Input identity and explicit source-yield RNA readouts."""
import numpy as np


def validate_reference(types, donors, n_types, excluded=None):
    types=np.asarray(types);donors=np.asarray(donors,dtype=str)
    if (types.ndim!=1 or donors.shape!=types.shape or not len(types)
            or set(types.tolist())!=set(range(n_types)) or np.any(donors=='')
            or any('\t' in d or '\n' in d for d in donors)):
        raise ValueError('Actual aligned types and donor identities required')
    if excluded is not None and str(excluded) in set(donors):
        raise ValueError('Whole query donor must be excluded from reference')
    if len(set(donors))<2:
        raise ValueError('Native cross-subject variance requires multiple real donors')
    for kind in range(n_types):
        if len(set(donors[types==kind]))<2:
            raise ValueError('Each type needs at least two actual source donors')
    return True


def state_roles(rows):
    """Only observed stimulus presence defines condition, never truth/phenotype."""
    strengths=np.asarray([r['strength'] for r in rows],float)
    if strengths.shape!=(25,) or sorted(set(strengths))!=[0.,.25,.5,.75,1.]:
        raise ValueError('Exact original five-strength 25-query grid required')
    if any(np.sum(strengths==s)!=5 for s in [0.,.25,.5,.75,1.]):
        raise ValueError('All five original noise draws at every strength required')
    return np.where(strengths==0,'control','case')


def source_rna_readout(cell_fraction, full_source_yield):
    p=np.asarray(cell_fraction,float);mass=np.asarray(full_source_yield,float)
    if (p.ndim!=2 or mass.shape!=(p.shape[1],) or not np.isfinite(p).all()
            or not np.isfinite(mass).all() or np.any(p<0) or np.any(mass<=0)
            or not np.allclose(p.sum(1),1,atol=1e-7)):
        raise ValueError('Native simplex estimates and positive source RNA yields required')
    q=p*mass
    return q/q.sum(1,keepdims=True)


def ordered_predictions(values, observed_ids, expected_ids):
    observed=list(map(str,observed_ids));expected=list(map(str,expected_ids))
    x=np.asarray(values,float)
    if (x.ndim!=2 or len(x)!=len(observed) or len(set(observed))!=len(observed)
            or len(set(expected))!=len(expected) or set(observed)!=set(expected)):
        raise ValueError('Complete unique original query axis required')
    return x[[observed.index(s) for s in expected]]
