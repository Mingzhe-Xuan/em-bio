from dataclasses import asdict,dataclass
import math
import numpy as np


@dataclass(frozen=True)
class InstrumentSettings:
    offset: float=1.
    gram_denominator: str='leave_one_out'
    clone_selection: str='all_observed_union'
    state_model: str='known_one_hot_counts'
    capture_assumption: str='exogenous_by_time_and_type'
    physical_harvest: str='state_uniform_independent'
    mean_propagation: str='common_linear'

    def validate(self):
        if isinstance(self.offset,bool) or not math.isfinite(self.offset) or self.offset<0:
            raise ValueError('Finite nonnegative offset required')
        if self.gram_denominator not in ('leave_one_out','shared_count_negative_control'):
            raise ValueError('Unknown denominator setting')
        if self.clone_selection not in ('all_observed_union','intersection_negative_control'):
            raise ValueError('Unknown clone-selection setting')
        if self.state_model!='known_one_hot_counts':raise NotImplementedError('Only known count states implemented')
        if self.capture_assumption not in ('exogenous_by_time_and_type','endogenous_negative_control'):
            raise ValueError('Unknown capture assumption')
        if self.physical_harvest not in ('state_uniform_independent','state_dependent_negative_control'):
            raise ValueError('Unknown physical harvest assumption')
        if self.mean_propagation not in ('common_linear','clone_heterogeneous_negative_control'):
            raise ValueError('Unknown propagation assumption')
        return self


def bounded_clone_pairs(early,late,*,settings=None):
    """G_c=sum pair/(c+T-1), H_c=sum late outer early/(c+T).

    Rows with T<2 contribute zero to G; T=0 contributes zero to H, also for c=0.
    Counterparts using the same denominator or intersection selection are explicit
    negative controls and do not inherit the population operator identity.
    """
    settings=(settings or InstrumentSettings()).validate()
    X,Y=np.asarray(early,float),np.asarray(late,float)
    if X.ndim!=2 or X.shape[1]<1 or X.shape!=Y.shape or any(not np.all(np.isfinite(a)) or np.any(a<0) or np.any(a!=np.floor(a)) or np.any(a>2**26) for a in (X,Y)):
        raise ValueError('Aligned bounded nonnegative integer clone/state counts required')
    input_rows=len(X)
    if settings.clone_selection=='intersection_negative_control':
        keep=(X.sum(axis=1)>0)&(Y.sum(axis=1)>0);X,Y=X[keep],Y[keep]
    T=X.sum(axis=1);late_total=Y.sum(axis=1)
    wH=np.zeros(len(T));np.divide(1.,settings.offset+T,out=wH,where=T>0)
    wG=np.zeros(len(T))
    denominator=settings.offset+T-(1 if settings.gram_denominator=='leave_one_out' else 0)
    np.divide(1.,denominator,out=wG,where=T>=2)
    G=X.T@(wG[:,None]*X)
    np.fill_diagonal(G,np.sum(wG[:,None]*X*(X-1),axis=0))
    H=Y.T@(wH[:,None]*X)
    gmass=wG*T*(T-1);hmass=wH*T*late_total
    def concentration(weights):
        total=float(weights.sum())
        return {'total':total,'maximum_fraction':float(weights.max()/total) if total else None,
                'concentration_index':float(total**2/np.square(weights).sum()) if total else None}
    return {'G':G,'H':H,'settings':asdict(settings),'input_rows':input_rows,'retained_rows':len(X),
            'early_cells':int(T.sum()),'late_cells':int(late_total.sum()),
            'gram_contribution':concentration(gmass),'cross_contribution':concentration(hmass),
            'identity_applicable_if_sampling_assumptions_hold':settings.gram_denominator=='leave_one_out' and
                settings.clone_selection=='all_observed_union' and settings.capture_assumption=='exogenous_by_time_and_type' and
                settings.physical_harvest=='state_uniform_independent' and settings.mean_propagation=='common_linear',
            'rank_or_statistical_identification_certified':False}
