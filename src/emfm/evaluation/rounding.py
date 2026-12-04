"""Exact fixed-prediction MSE differences under shared three-part label rounding."""
import numpy as np


def shared_rounding_mse_bounds(first, second, nominal, groups, weights, delta):
    a,b,t=np.asarray(first,dtype=float),np.asarray(second,dtype=float),np.asarray(nominal,dtype=float)
    groups=np.asarray(groups);weights=np.asarray(weights,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=3 or a.shape!=b.shape or a.shape!=t.shape
            or groups.shape!=(len(a),) or weights.shape!=(len(a),) or not len(a)
            or not all(np.isfinite(x).all() for x in (a,b,t,weights)) or np.any(weights<=0)
            or not np.isclose(weights.sum(),1,rtol=0,atol=1e-12)
            or not np.isfinite(delta) or delta<0 or np.any(t<delta) or np.any(t>1-delta)
            or not np.allclose(t.sum(axis=1),1,rtol=0,atol=1e-12)):
        raise ValueError('Aligned finite three-part interior labels, positive unit-sum weights and bounded delta required')
    observed=float(np.sum(weights*np.mean((a-t)**2-(b-t)**2,axis=1)));radius=0.;details=[]
    for group in np.unique(groups):
        rows=groups==group
        if not np.allclose(t[rows],t[rows][0],rtol=0,atol=1e-12):
            raise ValueError('Each physical composition must have one shared nominal truth')
        direction=np.sum(weights[rows,None]*(a[rows]-b[rows]),axis=0)
        one=2*delta/3*float(direction.max()-direction.min());radius+=one
        details.append({'group':str(group),'weighted_prediction_difference':direction.tolist(),'mse_radius':one})
    return {'nominal_mse_difference':observed,'minimum_mse_difference':observed-radius,
            'maximum_mse_difference':observed+radius,'delta_per_component':float(delta),'groups':details,
            'scope':'Fixed predictions only; shared sum-zero nominal-label rounding, not pipetting or biological uncertainty'}
