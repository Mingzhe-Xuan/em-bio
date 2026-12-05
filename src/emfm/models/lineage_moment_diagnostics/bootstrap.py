"""Centered cluster multiplier diagnostic for explicitly supplied instruments."""
from dataclasses import asdict,dataclass
import math
import numpy as np
from emfm.models.lineage_consistency import fit_shared_operator


@dataclass(frozen=True)
class MomentDiagnosticSettings:
    bootstrap_replicates: int=199
    bootstrap_seed: int=612060901
    minimum_active_clones: int=20
    rank_tolerance: float=1e-9
    maximum_condition: float=1e6
    alpha: float=.05
    catalogue: str='global_zero_singleton_omission_only'
    independence: str='independent_barcode_clusters'

    def validate(self):
        for name,lower in [('bootstrap_replicates',1),('bootstrap_seed',0),('minimum_active_clones',2)]:
            value=getattr(self,name)
            if type(value) is not int or value<lower:raise ValueError('Invalid '+name)
        if not math.isfinite(self.rank_tolerance) or not 0<self.rank_tolerance<1:raise ValueError('Invalid rank tolerance')
        if not math.isfinite(self.maximum_condition) or self.maximum_condition<=1:raise ValueError('Invalid condition limit')
        if not math.isfinite(self.alpha) or not 0<self.alpha<1:raise ValueError('Invalid alpha')
        if self.catalogue not in ('global_zero_singleton_omission_only','unknown_filter_negative_control'):raise ValueError('Unknown catalogue')
        if self.independence not in ('independent_barcode_clusters','dependence_negative_control'):raise ValueError('Unknown independence')
        return self


def diagnose_moment_contributions(gram,cross,*,sampling_declaration_supported,settings=None):
    """Aligned n x J x k x k contributions, with one resampling weight per clone.

    Reference bootstrap tail fractions are retained for deliberately invalid
    instruments, but never relabelled as interpretable p-values.
    """
    settings=(settings or MomentDiagnosticSettings()).validate()
    G,H=np.asarray(gram,float),np.asarray(cross,float)
    if G.ndim!=4 or G.shape!=H.shape or G.shape[1]<2 or G.shape[2]<1 or G.shape[2]!=G.shape[3] or not np.isfinite(G).all() or not np.isfinite(H).all():
        raise ValueError('Aligned finite n x J x k x k contributions required')
    if type(sampling_declaration_supported) is not bool:raise ValueError('Explicit boolean sampling declaration required')
    input_clones=len(G);active=np.any(G!=0,axis=(1,2,3))|np.any(H!=0,axis=(1,2,3))
    G,H=G[active],H[active];n=len(G)
    supported=sampling_declaration_supported and settings.catalogue=='global_zero_singleton_omission_only' and settings.independence=='independent_barcode_clusters'
    result={'status':'not_fitted','settings':asdict(settings),'input_clones':input_clones,'active_clones':n,
        'inactive_rows_omitted':input_clones-n,'sampling_declaration_supported':supported,
        'p_value':None,'statistic':None,'reject_common_operator_at_alpha':None,
        'bootstrap_statistics':[],'bootstrap_reference_tail_fraction':None,
        'finite_sample_level_guaranteed':False,'biological_memory_identified':False,
        'physical_rates_identified':False,'method_novelty_established':False}
    if n<settings.minimum_active_clones:result['status']='insufficient_active_clones';return result
    Gbar,Hbar=G.mean(axis=0),H.mean(axis=0)
    fit=fit_shared_operator(Gbar,Hbar,settings=settings);result['shared_fit']=fit
    if fit['status']!='ok_shared_projection':result['status']=fit['status'];return result
    M=np.array(fit['operator']);statistic=n*fit['residual_squared_norm'];result['statistic']=statistic
    residual=H-np.einsum('ab,njbc->njac',M,G)
    residual_centered=residual-residual.mean(axis=0);gram_centered=G-Gbar
    rng=np.random.default_rng(settings.bootstrap_seed);failures=0
    for _ in range(settings.bootstrap_replicates):
        weights=2*rng.integers(0,2,size=n)-1
        Gstar=Gbar+np.tensordot(weights,gram_centered,axes=(0,0))/n
        Hstar=np.einsum('ab,jbc->jac',M,Gstar)+np.tensordot(weights,residual_centered,axes=(0,0))/n
        draw=fit_shared_operator(Gstar,Hstar,settings=settings)
        if draw['status']!='ok_shared_projection':
            failures+=1;result['bootstrap_statistics'].append(None)
        else:result['bootstrap_statistics'].append(n*draw['residual_squared_norm'])
    result['bootstrap_failures']=failures
    if failures:result['status']='bootstrap_rank_or_condition_failure';return result
    tail=(1+sum(t>=statistic for t in result['bootstrap_statistics']))/(settings.bootstrap_replicates+1)
    result['bootstrap_reference_tail_fraction']=tail
    if not supported:result['status']='control_without_sampling_guarantee';return result
    result.update(status='ok_asymptotic_wild_bootstrap_diagnostic',p_value=tail,reject_common_operator_at_alpha=tail<=settings.alpha)
    return result
