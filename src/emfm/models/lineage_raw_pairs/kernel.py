"""Two-state trace-zero exponential and analytic derivatives, without inversion."""
import numpy as np


def generator_kernel(parameters, lags):
    p = np.asarray(parameters, dtype=float); lags = np.asarray(lags, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)) or lags.ndim != 1 or not np.all(np.isfinite(lags)) or np.any(lags <= 0):
        raise ValueError('Finite [contrast, log b, log c] and positive lags required')
    contrast, b, c = p[0], float(np.exp(p[1])), float(np.exp(p[2]))
    if not np.isfinite(b*c) or b <= 0 or c <= 0: raise ValueError('Finite positive off-diagonal rates required')
    v = contrast**2+b*c; omega = float(np.sqrt(v))
    A = np.array([[contrast, b], [c, -contrast]])
    dA = np.array([[[1.,0.],[0.,-1.]], [[0.,b],[0.,0.]], [[0.,0.],[c,0.]]])
    dv = np.array([2*contrast, b*c, b*c])
    matrices = []; jacobians = []
    for t in lags:
        x = omega*t
        if abs(x) < 1e-4:
            cosh = 1+v*t*t/2+v*v*t**4/24
            factor = t+v*t**3/6+v*v*t**5/120
            dc = t*t/2+v*t**4/12+v*v*t**6/240
            ds = t**3/6+v*t**5/60+v*v*t**7/1680
        else:
            cosh = float(np.cosh(x)); sinh = float(np.sinh(x))
            factor = sinh/omega
            dc = t*sinh/(2*omega)
            ds = (t*omega*cosh-sinh)/(2*omega**3)
        matrices.append(cosh*np.eye(2)+factor*A)
        jacobians.append(dv[:,None,None]*(dc*np.eye(2)+ds*A)+factor*dA)
    return np.asarray(matrices), np.asarray(jacobians)
