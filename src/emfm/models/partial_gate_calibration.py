"""Shared RNA-yield calibration from explicitly defined partial assay ratios."""
import numpy as np
from scipy.optimize import least_squares,minimize


def gate_arrays(gates,components):
    if type(components) is not int or components<2 or not gates:
        raise ValueError('At least two components and explicit gates required')
    a=np.zeros((len(gates),components));b=a.copy();names=[]
    for i,g in enumerate(gates):
        names.append(g['key']);left=g['numerator'];right=g['denominator']
        if (not isinstance(g['key'],str) or not g['key'].strip()
                or not isinstance(left,(list,tuple)) or not isinstance(right,(list,tuple)) or not left or not right
                or any(type(k) is not int or not 0<=k<components for k in list(left)+list(right))
                or len(set(left))!=len(left) or len(set(right))!=len(right)
                or not set(left)<set(right)):
            raise ValueError('Every gate needs a unique proper nonempty numerator within its known parent')
        a[i,left]=1;b[i,right]=1
    if len(set(names))!=len(names):raise ValueError('Unique gate names required')
    return a,b


def simplex(values):
    x=np.asarray(values,dtype=float)
    if (x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all() or np.any(x<0)
            or not np.allclose(x.sum(axis=1),1,atol=1e-8,rtol=0)):
        raise ValueError('Finite complete simplex rows required')
    return x


def measure_gates(fractions,gates):
    x=simplex(fractions);a,b=gate_arrays(gates,x.shape[1]);denominator=x@b.T
    observed=denominator>1e-12;values=np.full(denominator.shape,np.nan)
    np.divide(x@a.T,denominator,out=values,where=observed)
    return values,observed


def fit_partial_gate_yields(read_fractions,values,observed,gates,groups,*,method='algebraic',floor=1e-8):
    q=simplex(read_fractions);y=np.asarray(values,dtype=float);mask=np.asarray(observed)
    group=np.asarray(groups);k=q.shape[1];a,b=gate_arrays(gates,k)
    if (method not in ('algebraic','gate-residual') or type(floor) not in (int,float)
            or not np.isfinite(floor) or not 0<floor<1/k or y.shape!=(len(q),len(gates))
            or mask.shape!=y.shape or mask.dtype!=bool or group.shape!=(len(q),)
            or not mask.any() or not np.isfinite(y[mask]).all() or np.any((y[mask]<0)|(y[mask]>1))):
        raise ValueError('Valid observed-only ratio labels, masks, groups and fixed method required')
    samples,columns=np.nonzero(mask);qr=q[samples];aa=a[columns];bb=b[columns];target=y[mask]
    if np.any(np.sum(qr*bb,axis=1)<=0):
        raise ValueError('Observed positive-parent ratios cannot be fitted from zero parent read mass')
    unique,counts=np.unique(group[samples],return_counts=True);count=dict(zip(unique.tolist(),counts.tolist()))
    weights=np.asarray([1/(len(unique)*count[g]) for g in group[samples]])
    constraint=qr*(aa-target[:,None]*bb);weighted=constraint*np.sqrt(weights[:,None]);gram=weighted.T@weighted
    objective=lambda eta:float(eta@gram@eta)
    initial=np.ones(k)/k
    fit=minimize(objective,initial,jac=lambda eta:2*gram@eta,method='SLSQP',bounds=[(floor,1)]*k,
                 constraints={'type':'eq','fun':lambda eta:eta.sum()-1,'jac':lambda eta:np.ones(k)},
                 options={'maxiter':2000,'ftol':1e-14})
    if not fit.success or not np.isfinite(fit.x).all():raise RuntimeError('Positive algebraic calibration did not converge')
    eta=np.maximum(fit.x,floor);eta/=eta.sum()
    def evaluate(current):
        mass=qr*current;denominator=np.sum(mass*bb,axis=1)
        prediction=np.sum(mass*aa,axis=1)/denominator
        return prediction,denominator
    before,_=evaluate(eta);initial_gate_mse=float(np.sum(weights*(before-target)**2));iterations=int(fit.nit)
    if method=='gate-residual':
        scale=1-k*floor
        def probabilities(theta):
            z=np.r_[theta,0.];z-=z.max();v=np.exp(z);return v/v.sum()
        def unpack(theta):return floor+scale*probabilities(theta)
        def residual(theta):
            prediction,_=evaluate(unpack(theta));return np.sqrt(weights)*(prediction-target)
        def jacobian(theta):
            prob=probabilities(theta);prediction,denominator=evaluate(floor+scale*prob)
            gate_gradient=qr*(aa-prediction[:,None]*bb)/denominator[:,None]
            return (gate_gradient@(scale*(np.diag(prob)-np.outer(prob,prob)))[:,:-1])*np.sqrt(weights[:,None])
        prob=np.maximum((eta-floor)/scale,1e-12);prob/=prob.sum()
        start=np.clip(np.log(prob[:-1]/prob[-1]),-30,30)
        direct=least_squares(residual,start,jac=jacobian,bounds=(-30,30),max_nfev=2000,
                             ftol=1e-12,xtol=1e-12,gtol=1e-12)
        if not direct.success:raise RuntimeError('Direct partial-gate calibration did not converge')
        eta=unpack(direct.x);iterations=int(direct.nfev)
    prediction,_=evaluate(eta);gate_mse=float(np.sum(weights*(prediction-target)**2))
    if method=='gate-residual' and gate_mse>initial_gate_mse+1e-10:
        raise RuntimeError('Direct gate loss must not increase from its fixed algebraic initialization')
    singular=np.linalg.svd(weighted,compute_uv=False);singular=np.r_[singular,np.zeros(k-len(singular))]
    tolerance=1e-10*max(1.,float(singular[0]));rank=int(np.sum(singular>tolerance))
    exact=bool(np.linalg.norm(weighted@eta)<=tolerance and np.min(eta)>2*floor)
    certified=bool(exact and rank==k-1)
    status=('unique-positive-ray-under-exact-model' if certified else
            'nonunique-under-exact-model' if exact and rank<k-1 else 'no-exact-positive-ray-certificate')
    gain=1/eta;gain/=np.exp(np.log(gain).mean())
    return {'relative_inverse_yields':eta,'relative_source_yields':gain,'method':method,'iterations':iterations,
            'observed_scalar_readouts':int(mask.sum()),'technical_libraries_with_labels':int(np.sum(mask.any(axis=1))),
            'distinct_composition_labels':len(unique),'weighted_gate_mse':gate_mse,'algebraic_initial_gate_mse':initial_gate_mse,
            'weighted_constraint_residual':float(np.linalg.norm(weighted@eta)),
            'constraint_singular_values':singular,'ideal_constraint_rank':rank,'ideal_nullity':k-rank,
            'exact_positive_ray_certificate':certified,'identifiability_status':status,
            'floor_degenerate_components':int(np.sum(eta<=2*floor)),
            'scope':'Existing constrained least squares, not new EM. Noisy rank is not population identifiability; an uncertified point must not be described as unique biological recovery.'}
