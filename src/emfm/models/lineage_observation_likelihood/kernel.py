"""Finite offspring kernels and mutually exclusive destructive observation."""
from collections import defaultdict
from dataclasses import dataclass
import math
from numbers import Integral


@dataclass(frozen=True)
class ObservationSettings:
    early_harvest: float=.5
    early_capture: tuple=(.4,.4)
    minimum_early_observed: int=2
    max_initial_cells: int=32
    max_offspring_cells: int=16

    def validate(self):
        if not math.isfinite(self.early_harvest) or not 0<=self.early_harvest<=1:raise ValueError('Invalid harvest')
        _probabilities(self.early_capture)
        if type(self.minimum_early_observed) is not int or self.minimum_early_observed<0:raise ValueError('Invalid enrollment threshold')
        if type(self.max_initial_cells) is not int or self.max_initial_cells<1 or type(self.max_offspring_cells) is not int or self.max_offspring_cells<1:
            raise ValueError('Positive finite implementation bounds required')
        return self


def _counts(value):
    if len(value)!=2 or any(isinstance(x,bool) or not isinstance(x,Integral) or x<0 for x in value):
        raise ValueError('Two nonnegative integer counts required')
    return tuple(map(int,value))


def _probabilities(value):
    if len(value)!=2 or any(not math.isfinite(p) or not 0<=p<=1 for p in value):raise ValueError('Two probabilities required')
    return tuple(map(float,value))


def _pmf(value,maximum):
    result={}
    for counts,p in value.items():
        counts=_counts(counts)
        if sum(counts)>maximum:raise ValueError('Offspring support exceeds explicit bound; no truncation')
        if not math.isfinite(p) or p<0:raise ValueError('Nonnegative finite probability required')
        result[counts]=float(p)
    if not result or not math.isclose(math.fsum(result.values()),1.,rel_tol=0,abs_tol=1e-12):
        raise ValueError('Normalized finite offspring PMF required; do not renormalize a truncated tail')
    return result


def _binomial(n,k,p):return math.comb(n,k)*p**k*(1-p)**(n-k) if 0<=k<=n else 0.


def _convolve(left,right):
    result=defaultdict(float)
    for a,pa in left.items():
        for b,pb in right.items():
            if pa and pb:result[(a[0]+b[0],a[1]+b[1])]+=pa*pb
    return dict(result)


def thin_offspring_pmf(offspring,capture,*,max_offspring_cells=16):
    """Independent endpoint detection, including a uniform late harvest in capture."""
    offspring=_pmf(offspring,max_offspring_cells);q=_probabilities(capture);result=defaultdict(float)
    for (a,b),p in offspring.items():
        for i in range(a+1):
            for j in range(b+1):result[(i,j)]+=p*_binomial(a,i,q[0])*_binomial(b,j,q[1])
    return dict(result)


def enrollment_probability(initial_counts,*,settings=None):
    settings=(settings or ObservationSettings()).validate();N=_counts(initial_counts)
    if sum(N)>settings.max_initial_cells:raise ValueError('Initial support exceeds bound; no clipping')
    p=tuple(settings.early_harvest*q for q in settings.early_capture)
    return math.fsum(_binomial(N[0],a,p[0])*_binomial(N[1],b,p[1])
        for a in range(N[0]+1) for b in range(N[1]+1) if a+b>=settings.minimum_early_observed)


def joint_probability(early,late,initial_counts,observed_offspring_pmfs,*,settings=None):
    """p(X,Y|N) for fixed, normalized late-observed offspring kernels.

    Kernels describe one remaining early cell. N is a candidate latent component,
    not an observed truth. This prototype does not estimate these kernels/rates.
    """
    settings=(settings or ObservationSettings()).validate();N=_counts(initial_counts);X=_counts(early);Y=_counts(late)
    if sum(N)>settings.max_initial_cells:raise ValueError('Initial support exceeds bound; no clipping')
    if len(observed_offspring_pmfs)!=2:raise ValueError('One kernel per early cell type required')
    pmfs=[_pmf(p,settings.max_offspring_cells) for p in observed_offspring_pmfs]
    p=tuple(settings.early_harvest*q for q in settings.early_capture)
    mass=math.prod(_binomial(n,x,prob) for n,x,prob in zip(N,X,p))
    if mass==0:return 0.
    late_pmf={(0,0):1.}
    for b in range(2):
        potential=N[b]-X[b]
        if not potential:continue
        r=(1-settings.early_harvest)/(1-p[b])
        single=defaultdict(float);single[(0,0)]=1-r
        for counts,probability in pmfs[b].items():single[counts]+=r*probability
        for _ in range(potential):late_pmf=_convolve(late_pmf,single)
    return mass*late_pmf.get(Y,0.)
