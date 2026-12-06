"""Fixed reference signatures and observed positive-call probabilities."""
import numpy as np


def validate_inputs(new,total,phi,q):
    n=np.asarray(new,dtype=float);t=np.asarray(total,dtype=float);p=np.asarray(phi,dtype=float);q=np.asarray(q,dtype=float)
    if n.ndim!=1 or t.shape!=n.shape or p.ndim!=2 or p.shape[0]!=len(n) or q.shape!=p.shape or p.shape[1]<2:raise ValueError('Gene axes and at least two type columns required')
    if any(np.any(~np.isfinite(a)) for a in (n,t,p,q)):raise ValueError('Finite inputs required')
    if np.any(n<0) or np.any(t<n) or t.sum()<=0 or np.any(n!=np.rint(n)) or np.any(t!=np.rint(t)):raise ValueError('Integer nested new/total counts required, without clipping or inferred fractions')
    if np.any(p<=0) or not np.allclose(p.sum(axis=0),1.,atol=1e-10,rtol=0):raise ValueError('Explicitly smoothed positive normalized reference columns required')
    if np.any(q<=0) or np.any(q>=1):raise ValueError('Explicitly calibrated/smoothed interior tag probabilities required')
    return n,t,p,q


def likelihood(theta,n,t,p,q,*,conditional):
    """Log likelihood without theta-independent count combinatorial constants."""
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(p.shape[1],) or np.any(~np.isfinite(theta)) or np.any(theta<=0) or not np.isclose(theta.sum(),1.,atol=1e-10,rtol=0):raise ValueError('Positive simplex weights required')
    plus=(p*q)@theta;minus=(p*(1-q))@theta;s=p@theta
    value=float(n@np.log(plus)+(t-n)@np.log(minus))
    score=(p*q).T@(n/plus)+(p*(1-q)).T@((t-n)/minus)
    if conditional:value-=float(t@np.log(s));score-=p.T@(t/s)
    return value,score


def information(theta,total,phi,q):
    """Local conditional information in beta=log(theta[:-1]/theta[-1])."""
    rho=phi*theta[None,:]/(phi@theta)[:,None];r=(rho*q).sum(axis=1)
    derivative=(rho*(q-r[:,None]))[:,:-1]
    fisher=derivative.T@((total/(r*(1-r)))[:,None]*derivative)
    eigen=np.linalg.eigvalsh(fisher);scale=max(float(eigen[-1]),1e-30)
    rank=int(np.count_nonzero(eigen>max(scale*1e-8,1e-12)))
    return {'beta_fisher':fisher.tolist(),'eigenvalues':eigen.tolist(),'rank':rank,'parameters':len(theta)-1,
        'locally_identifiable':rank==len(theta)-1,'meaning':'fixed known phi and observed-tag q only, not proof of calibration or global identifiability'}
