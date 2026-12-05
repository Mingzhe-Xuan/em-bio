"""Optional model-derived starts; retain roots and ambiguity, no default change."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .cell_loads import DiscreteCellLoads, fit_cell_specific_pool_em
from .moments import two_cell_read_moments
from .settings import CellPoolSettings


@dataclass(frozen=True)
class CalibratedStartFit:
    selected_fit: object
    fitted_candidates: tuple
    root_report: dict
    training_equivalent_indices: tuple
    multiple_equivalent_candidates: bool


def calibrated_pair_starts(counts, reference, load_distribution, *, pool_sizes=2,
                            weights=None, log_yield_bound=12., grid_points=129):
    """Find sign-changing calibrated moment roots for two types/two-cell pools.

    This finite scan is an initialization procedure, not an exhaustive root or
    global-identifiability certificate. Noisy infeasible moments remain failures.
    """
    if np.asarray(reference).ndim!=2 or np.asarray(reference).shape[1]!=2:
        raise NotImplementedError("Calibrated moment starts currently support two types")
    if not isinstance(load_distribution, DiscreteCellLoads):
        raise ValueError("Explicit calibrated cell-load distribution required")
    load_distribution.validate(2)
    if not np.isfinite(log_yield_bound) or not 0<log_yield_bound<=100 or not isinstance(grid_points,int) or grid_points<3:
        raise ValueError("Positive log-yield bound and at least three grid points required")
    moments=two_cell_read_moments(counts,reference,pool_sizes,weights=weights)
    mass=float(moments.second[0,1])
    report={'scope':'Finite sign-changing root scan; tangent/missed roots and global uniqueness are not certified.',
            'candidates':[],'rejected_roots':[],'failure':None}
    if mass<=0:
        report['failure']='Nonpositive empirical mixed-pair moment';return report
    target=float(moments.third[0,0,1]/mass)
    if not 0<target<1:
        report['failure']='Empirical pair moment ratio outside (0,1)';return report
    u=np.asarray(load_distribution.relative_loads[0])[:,None]
    v=np.asarray(load_distribution.relative_loads[1])[None,:]
    rho=np.outer(load_distribution.probabilities[0],load_distribution.probabilities[1])
    def pair(alpha):
        r=np.exp(alpha)*u/(np.exp(alpha)*u+v)
        w=r*(1-r)
        return float(np.sum(rho*r)),float(np.sum(rho*w)),float(np.sum(rho*w*r)/np.sum(rho*w))
    def equation(alpha):return pair(alpha)[2]-target
    grid=np.linspace(-log_yield_bound,log_yield_bound,grid_points)
    values=[equation(x) for x in grid];roots=[]
    for i in range(len(grid)-1):
        if abs(values[i])<1e-12:roots.append(float(grid[i]))
        if np.isfinite(values[i]) and np.isfinite(values[i+1]) and values[i]*values[i+1]<0:
            roots.append(float(brentq(equation,grid[i],grid[i+1],xtol=1e-12)))
    if abs(values[-1])<1e-12:roots.append(float(grid[-1]))
    unique=[]
    for alpha in sorted(roots):
        if not unique or abs(alpha-unique[-1])>1e-7:unique.append(alpha)
    for alpha in unique:
        first,denominator,_=pair(alpha)
        mixed=mass/denominator
        pure_A=float(moments.first[0])-mixed*first
        omega=np.array([1-mixed-pure_A,mixed,pure_A])
        p=pure_A+.5*mixed
        row={'log_yields':[alpha,0.],'cell_fractions':[p,1-p],
             'count_probabilities':omega.tolist(),'moment_equation_residual':equation(alpha)}
        if np.any(omega<0) or not 0<p<1:
            report['rejected_roots'].append({**row,'reason':'Infeasible empirical count probabilities'})
        else:report['candidates'].append(row)
    if not report['candidates']:report['failure']='No feasible sign-changing calibrated root found'
    return report


def fit_calibrated_pair_from_moments(counts, reference, load_distribution, *,
                                      pool_sizes=2, weights=None, settings=None,
                                      max_iterations=2_000, tolerance=1e-10,
                                      log_yield_bound=12., grid_points=129,
                                      include_uniform=False, equivalent_tolerance=1e-8,
                                      max_states=50_000):
    """Fit each model-derived start; selection uses analyzed-data likelihood only.

    Equivalent but materially different fits cause explicit ambiguity, with all
    fits retained. One surviving candidate does not prove global uniqueness.
    """
    settings=CellPoolSettings(rna_yield_variation='cell_specific') if settings is None else settings
    report=calibrated_pair_starts(counts,reference,load_distribution,pool_sizes=pool_sizes,
                                  weights=weights,log_yield_bound=log_yield_bound,grid_points=grid_points)
    starts=list(report['candidates'])
    if include_uniform:
        starts.append({'cell_fractions':[.5,.5],'log_yields':[0.,0.],
                       'count_probabilities':None,'scope':'Explicit additional uniform control'})
    if not starts:raise ValueError(report['failure'])
    fitted=[]
    for start in starts:
        fitted.append(fit_cell_specific_pool_em(counts,reference,pool_sizes,
                      load_distribution=load_distribution,weights=weights,settings=settings,
                      initial_cell_fractions=start['cell_fractions'],initial_log_yields=start['log_yields'],
                      initial_count_probabilities=(start['count_probabilities'] if settings.cell_count_prior=='unrestricted' else None),
                      max_iterations=max_iterations,tolerance=tolerance,log_yield_bound=log_yield_bound,
                      max_states=max_states))
    scores=np.array([r.log_likelihood_trace[-1] for r in fitted]);best=int(np.argmax(scores))
    equivalent=tuple(int(i) for i in np.flatnonzero(scores>=scores[best]-equivalent_tolerance))
    parameter_rows=np.array([np.r_[fitted[i].cell_fractions,np.log(fitted[i].relative_rna_yields)] for i in equivalent])
    ambiguous=len(equivalent)>1 and float(np.max(np.ptp(parameter_rows,axis=0)))>1e-4
    return CalibratedStartFit(None if ambiguous else fitted[best],tuple(fitted),report,equivalent,ambiguous)
