"""Bounded early size-bin functions with the destructive-sampling bin shift."""
from dataclasses import asdict,dataclass
import numpy as np
from emfm.models.lineage_instruments import InstrumentSettings,bounded_clone_pairs


@dataclass(frozen=True)
class CountBinSettings:
    bins: tuple=((1,1),(2,2),(3,None))
    gram_bin_rule: str='leave_one_out'
    clone_selection: str='all_observed_union'
    capture_assumption: str='exogenous_by_time_and_type'
    physical_harvest: str='state_uniform_independent'
    mean_propagation: str='common_linear'

    def instrument(self):
        return InstrumentSettings(offset=0,clone_selection=self.clone_selection,capture_assumption=self.capture_assumption,
                                  physical_harvest=self.physical_harvest,mean_propagation=self.mean_propagation)

    def validate(self):
        self.instrument().validate()
        if self.gram_bin_rule not in ('leave_one_out','unshifted_negative_control'):raise ValueError('Unknown bin rule')
        if len(self.bins)<2:raise ValueError('At least two bins required')
        next_lower=1
        for i,interval in enumerate(self.bins):
            if len(interval)!=2:raise ValueError('Each bin needs lower/upper bounds')
            lower,upper=interval
            if type(lower) is not int or lower!=next_lower:raise ValueError('Contiguous integer partition starting at1 required')
            if upper is None:
                if i!=len(self.bins)-1:raise ValueError('Only final bin may be unbounded')
            else:
                if type(upper) is not int or upper<lower or i==len(self.bins)-1:
                    raise ValueError('Finite integer bins then unbounded final bin required')
                next_lower=upper+1
        return self


def count_bin_contributions(early,late,*,settings=None):
    """Return G/H arrays n x bins x states x states; bins apply to T-1 and T."""
    settings=(settings or CountBinSettings()).validate()
    X,Y=np.asarray(early,float),np.asarray(late,float)
    reference=bounded_clone_pairs(X,Y,settings=settings.instrument())
    if settings.clone_selection=='intersection_negative_control':
        keep=(X.sum(axis=1)>0)&(Y.sum(axis=1)>0);X,Y=X[keep],Y[keep]
    n,k=X.shape;T=X.sum(axis=1);wG=np.zeros(n);wH=np.zeros(n)
    np.divide(1.,T-1,out=wG,where=T>=2);np.divide(1.,T,out=wH,where=T>0)
    factorial=X[:,:,None]*X[:,None,:];indices=np.arange(k)
    factorial[:,indices,indices]=X*(X-1);cross=Y[:,:,None]*X[:,None,:]
    G=np.zeros((n,len(settings.bins),k,k));H=np.zeros_like(G)
    gram_argument=T-1 if settings.gram_bin_rule=='leave_one_out' else T
    for j,(lower,upper) in enumerate(settings.bins):
        gram_mask=gram_argument>=lower;cross_mask=T>=lower
        if upper is not None:gram_mask&=gram_argument<=upper;cross_mask&=T<=upper
        G[:,j]=factorial*(wG*gram_mask)[:,None,None]
        H[:,j]=cross*(wH*cross_mask)[:,None,None]
    if not np.allclose(G.sum(axis=(0,1)),reference['G'],rtol=1e-12,atol=1e-12) or not np.allclose(H.sum(axis=(0,1)),reference['H'],rtol=1e-12,atol=1e-12):
        raise ValueError('Partition must preserve original c0 aggregate')
    return G,H,{'input_clones':len(early),'retained_clones':n,'settings':asdict(settings),
        'identity_applicable_if_sampling_assumptions_hold':reference['identity_applicable_if_sampling_assumptions_hold'] and settings.gram_bin_rule=='leave_one_out',
        'finite_sample_diagnostic_calibrated':False,'biological_memory_identified':False}
