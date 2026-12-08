"""Explicit RNA panel units for optional zero-refit author readouts."""
import numpy as np
from scipy import sparse
from emfm.models.count_mixture import rna_fractions_from_read_weights


def source_retained_rna(source,types,k,mask):
    source=sparse.csr_matrix(source,dtype=float);types=np.asarray(types);mask=np.asarray(mask,bool)
    if mask.shape!=(source.shape[1],) or not mask.any() or len(types)!=source.shape[0]:raise ValueError('Exact actual source and gene selection axes required')
    totals=np.asarray(source.sum(axis=1)).ravel();valid=totals>0
    normalized=source[valid].multiply(1/totals[valid,None]).tocsr();t=types[valid];mass=[]
    for j in range(k):
        rows=normalized[t==j]
        if not rows.shape[0]:raise ValueError('Actual source measurements per type required')
        mass.append(float(np.asarray(rows[:,mask].sum(axis=1)).mean()))
    mass=np.asarray(mass)
    if np.any(mass<=0) or np.any(mass>1+1e-12):raise ValueError('Positive retained source RNA mass required')
    return mass


def bayesprism_panel_audit(source,types,k,selected_genes,queries):
    """Audit the native selected panel against the actual raw pooled reference.

    The R caller assigns g1..gG to the immutable original gene axis. Native
    BayesPrism collapses raw counts by type before normalizing, so library-wise
    mean relative expression is the wrong retained-mass convention here.
    """
    source=sparse.csr_matrix(source,dtype=float);types=np.asarray(types);x=np.asarray(queries,float)
    if (source.ndim!=2 or types.shape!=(source.shape[0],) or type(k) is not int or k<1
            or not np.issubdtype(types.dtype,np.integer) or set(types.tolist())!=set(range(k))
            or not np.isfinite(source.data).all() or np.any(source.data<0)
            or x.ndim!=2 or x.shape[1]!=source.shape[1] or not np.isfinite(x).all()
            or np.any(x<0) or np.any(x.sum(1)<=0)):
        raise ValueError('Actual raw source, complete ordered types and original query gene axis required')
    names=list(selected_genes);axis={'g'+str(i+1):i for i in range(source.shape[1])}
    if not names or len(set(names))!=len(names) or any(n not in axis for n in names):
        raise ValueError('Exact nonempty unique native selected gene IDs from the original axis required')
    positions=np.asarray([axis[n] for n in names],int);mask=np.zeros(source.shape[1],bool);mask[positions]=True
    retained=[]
    for j in range(k):
        rows=source[types==j];total=float(rows.sum());visible=float(rows[:,mask].sum())
        if total<=0 or visible<=0:raise ValueError('Every raw pooled type must retain positive source RNA')
        retained.append(visible/total)
    removed=1-x[:,mask].sum(1)/x.sum(1)
    return np.asarray(retained),{
        'selected_gene_positions':positions.tolist(),'selected_genes':len(names),'original_genes':source.shape[1],
        'source_retained_type_rna':retained,'source_retained_mass_convention':'Raw counts pooled within type, then panel mass ratio; same convention as native collapse',
        'query_removed_RNA_fractions':removed.tolist(),
        'reference_update_guarantees_retained_mass_transfer':False,
        'native_reference_smoothing_changes_not_corrected_by_this_extrapolation':True}


def conditional_to_full_rna(conditional,retained):
    """Assume the type-specific source retained-RNA share transfers to queries."""
    conditional=np.asarray(conditional,float);retained=np.asarray(retained,float)
    if (conditional.ndim!=2 or retained.shape!=(conditional.shape[1],) or not np.isfinite(retained).all()
            or np.any(retained<=0) or np.any(retained>1+1e-12)
            or np.any(conditional<0) or not np.allclose(conditional.sum(axis=1),1,atol=1e-8,rtol=0)):
        raise ValueError('Finite conditional simplex and matched positive retained-RNA shares required')
    return rna_fractions_from_read_weights(conditional,retained)


def reference_mixture_to_full_rna(conditional,reference_weights,retained):
    """Invert panel conditioning for each native within-type reference mixture.

    Native weights mix normalized *visible-panel* reference profiles. Under
    those same fixed full reference profiles their full-RNA masses are 1/r.
    This is a declared source-profile transfer assumption, not new labels.
    """
    q=np.asarray(conditional,float)
    if q.ndim!=2 or len(reference_weights)!=q.shape[1] or len(retained)!=q.shape[1]:
        raise ValueError('Aligned native reference mixtures required')
    mass=[]
    for j,(weights,r) in enumerate(zip(reference_weights,retained)):
        w=np.asarray(weights,float);r=np.asarray(r,float)
        if (w.ndim!=2 or w.shape!=(len(q),len(r)) or not np.isfinite(w).all()
                or np.any(w<0) or not np.all(np.isclose(w.sum(axis=1),1,atol=1e-6)
                                              | ((q[:,j]==0)&(w.sum(axis=1)==0)))
                or not np.isfinite(r).all() or np.any(r<=0) or np.any(r>1+1e-8)):
            raise ValueError('Positive retained fractions and native within-type simplex required')
        mass.append((w/r).sum(axis=1))
    full=q*np.column_stack(mass)
    if not np.isfinite(full).all() or np.any(full<0) or np.any(full.sum(axis=1)<=0):raise ValueError('Invalid native type coefficients')
    return full/full.sum(axis=1,keepdims=True)
