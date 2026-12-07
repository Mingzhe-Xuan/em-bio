"""Outer bounds for physical type readouts at frozen fitted support probabilities."""
from time import perf_counter
import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog


def dual_lower_bound(a,b,c,multiplier,rhs_error):
    """For Aw=b_true, w>=0, sum w=1; b_true lies in the audited RHS box."""
    a,b,c,multiplier,rhs_error=[np.asarray(v,float) for v in (a,b,c,multiplier,rhs_error)]
    if (a.ndim!=2 or b.shape!=(len(a),) or c.shape!=(a.shape[1],) or multiplier.shape!=b.shape or rhs_error.shape!=b.shape
        or not all(np.isfinite(v).all() for v in [a,b,c,multiplier,rhs_error]) or np.any(rhs_error<0)):raise ValueError('Finite aligned dual data and nonnegative RHS error required')
    eps=np.finfo(float).eps;t=len(b)*eps
    if t>=.01:raise ValueError('Audited finite dot-product size required')
    gamma=t/(1-t);inflated=gamma/(1-gamma);dot=a.T@multiplier;residual=c-dot
    residual_error=inflated*(np.abs(a).T@np.abs(multiplier))+4*eps*(np.abs(c)+np.abs(dot))
    value=float(b@multiplier);roundoff=inflated*float(np.abs(b)@np.abs(multiplier))
    rhs_margin=float(np.abs(multiplier)@rhs_error)/(1-gamma)
    margin=rhs_margin+roundoff+16*eps*(1+abs(value)+float(np.max(np.abs(residual)))+float(np.max(residual_error))+rhs_margin+roundoff)
    lower=value+float(np.min(residual-residual_error))-margin
    if not all(np.isfinite(v).all() for v in [dot,residual,residual_error,value,margin,lower]):raise FloatingPointError('Nonfinite arithmetic cannot certify a readout bound')
    return {'lower_bound':lower,'minimum_dual_residual':float(np.min(residual)),'roundoff_and_rhs_margin':margin,
        'proof':'c.w=b_true.lambda+(c-A.T.lambda).w >= b.lambda-|lambda|.rhs_error+min_j(c-A.T.lambda)_j; simplex mass one; dot/subtraction margins subtracted'}


def feasible_type_bounds(profiles,weights,positive,*,types,templates,tolerance=1e-7):
    started=perf_counter();p=np.asarray(profiles,float);w=np.asarray(weights,float);positive=np.asarray(positive,bool)
    if (p.ndim!=2 or p.shape[1]!=types*templates or w.shape!=(p.shape[1],) or positive.shape!=(len(p),)
        or not np.isfinite(p).all() or not np.isfinite(w).all() or np.any(p<=0) or np.any(w<0) or abs(w.sum()-1)>1e-8
        or not np.allclose(p.sum(axis=0),1,atol=1e-9,rtol=0) or not 0<tolerance<1):raise ValueError('Positive normalized conditional signatures and physical frozen weights required')
    supported=p[positive];scaled=supported/supported.mean(axis=1,keepdims=True);centered=scaled-scaled.mean(axis=1,keepdims=True)
    if len(centered):
        _,r,pivot=qr(centered.T,pivoting=True,mode='economic');diag=np.abs(np.diag(r));rank=int(np.sum(diag>max(1e-12,float(np.max(diag,initial=0))*1e-10)));selected=pivot[:rank]
    else:selected=np.empty(0,int)
    # Subsets of actual rows widen the feasible set: no approximate SVD equation
    # is substituted for a physical prediction constraint.
    a=np.row_stack([np.ones(p.shape[1]),scaled[selected]]);b=(a@w)/w.sum();b[0]=1.
    eps=np.finfo(float).eps;t=p.shape[1]*eps
    if t>=.01:raise ValueError('Audited finite source dimension required')
    gamma=t/(1-t)
    rhs_error=(8*gamma+16*eps)*np.maximum(1,np.max(np.abs(a),axis=1));rhs_error[0]=0.
    results=[]
    for k in range(types):
        c=np.repeat(np.eye(types)[k],templates);bounds=[]
        for direction in [1.,-1.]:
            objective=direction*c;fit=linprog(objective,A_eq=a,b_eq=b,bounds=[(0.,None)]*len(w),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if not fit.success:return {'converged':False,'status':'readout_linear_oracle_failed','message':str(fit.message),'seconds':perf_counter()-started}
            certificate=dual_lower_bound(a,b,objective,np.asarray(fit.eqlin.marginals),rhs_error)
            bounds.append({'direction':direction,'certificate':certificate,'equality_dual':np.asarray(fit.eqlin.marginals),'oracle_iterations':int(fit.nit)})
        lower=max(0.,bounds[0]['certificate']['lower_bound']);upper=min(1.,-bounds[1]['certificate']['lower_bound'])
        actual=float(c@w/w.sum())
        if lower>actual+1e-10 or upper<actual-1e-10:raise FloatingPointError('Dual readout bounds exclude the physical fitted point')
        results.append({'type':k,'lower':lower,'upper':upper,'width':max(0.,upper-lower),'fitted_fraction':actual,'dual_bounds':bounds})
    passed=all(r['width']<=tolerance for r in results)
    return {'converged':bool(passed),'status':'physical_readout_range_passed' if passed else 'physical_readout_range_not_unique','types':results,
        'selected_supported_gene_rows':np.flatnonzero(positive)[selected],'total_supported_genes':int(positive.sum()),'rhs_roundoff_error_bound':rhs_error,
        'uses_only_a_relaxation_of_full_support_equations':True,'not_statistical_confidence_intervals':True,'population_global_identification_claim':False,
        'tolerance':tolerance,'seconds':perf_counter()-started}
