"""Fixed bounded instruments and a centered barcode-cluster wild bootstrap.

This is an asymptotic model diagnostic, not a finite-sample level guarantee or
identification of biological memory. Classical overidentification/bootstrap
machinery is used explicitly; no novelty of that machinery is claimed.
"""
from dataclasses import asdict,dataclass
import math
import numpy as np
from emfm.models.lineage_instruments import InstrumentSettings,bounded_clone_pairs


@dataclass(frozen=True)
class ConsistencySettings:
    offsets: tuple=(0.,1.,4.)
    bootstrap_replicates: int=199
    bootstrap_seed: int=612060901
    minimum_active_clones: int=20
    rank_tolerance: float=1e-9
    maximum_condition: float=1e6
    alpha: float=.05
    gram_denominator: str='leave_one_out'
    clone_selection: str='all_observed_union'
    capture_assumption: str='exogenous_by_time_and_type'
    physical_harvest: str='state_uniform_independent'
    catalogue: str='global_zero_singleton_omission_only'
    independence: str='independent_barcode_clusters'

    def validate(self):
        if len(self.offsets)<2 or len(set(self.offsets))!=len(self.offsets):
            raise ValueError('At least two distinct fixed offsets required')
        for c in self.offsets:self.instrument(c).validate()
        for key,lower in [('bootstrap_replicates',1),('bootstrap_seed',0),('minimum_active_clones',2)]:
            value=getattr(self,key)
            if isinstance(value,bool) or not isinstance(value,int) or value<lower:raise ValueError('Invalid '+key)
        if not math.isfinite(self.rank_tolerance) or not 0<self.rank_tolerance<1:raise ValueError('Invalid rank tolerance')
        if not math.isfinite(self.maximum_condition) or self.maximum_condition<=1:raise ValueError('Invalid condition limit')
        if not math.isfinite(self.alpha) or not 0<self.alpha<1:raise ValueError('Invalid alpha')
        if self.catalogue not in ('global_zero_singleton_omission_only','unknown_filter_negative_control'):
            raise ValueError('Unknown catalogue declaration')
        if self.independence not in ('independent_barcode_clusters','dependence_negative_control'):
            raise ValueError('Unknown independence declaration')
        return self

    def instrument(self,c):
        return InstrumentSettings(offset=c,gram_denominator=self.gram_denominator,
            clone_selection=self.clone_selection,capture_assumption=self.capture_assumption,
            physical_harvest=self.physical_harvest)


def clone_contributions(early,late,*,settings=None):
    """Return n x J x k x k arrays; no unobserved states or capture rates enter."""
    settings=(settings or ConsistencySettings()).validate()
    X,Y=np.asarray(early,float),np.asarray(late,float)
    references=[bounded_clone_pairs(X,Y,settings=settings.instrument(c)) for c in settings.offsets]
    if settings.clone_selection=='intersection_negative_control':
        keep=(X.sum(axis=1)>0)&(Y.sum(axis=1)>0);X,Y=X[keep],Y[keep]
    n,k=X.shape;T=X.sum(axis=1)
    factorial=X[:,:,None]*X[:,None,:]
    diagonal=np.arange(k);factorial[:,diagonal,diagonal]=X*(X-1)
    cross=Y[:,:,None]*X[:,None,:]
    G,H=np.zeros((n,len(settings.offsets),k,k)),np.zeros((n,len(settings.offsets),k,k))
    for j,c in enumerate(settings.offsets):
        wG=np.zeros(n);wH=np.zeros(n)
        np.divide(1.,c+T-(settings.gram_denominator=='leave_one_out'),out=wG,where=T>=2)
        np.divide(1.,c+T,out=wH,where=T>0)
        G[:,j]=factorial*wG[:,None,None];H[:,j]=cross*wH[:,None,None]
        if not np.allclose(G[:,j].sum(axis=0),references[j]['G'],rtol=1e-12,atol=1e-12):
            raise ValueError('Existing Gram statistic mismatch')
        if not np.allclose(H[:,j].sum(axis=0),references[j]['H'],rtol=1e-12,atol=1e-12):
            raise ValueError('Existing cross statistic mismatch')
    applicable=all(r['identity_applicable_if_sampling_assumptions_hold'] for r in references)
    applicable=applicable and settings.catalogue=='global_zero_singleton_omission_only' and settings.independence=='independent_barcode_clusters'
    return G,H,{'input_clones':len(early),'retained_clones':n,'sampling_declaration_supported':applicable}


def _wide(value):
    J,k,_=value.shape
    return value.transpose(1,0,2).reshape(k,J*k)


def fit_shared_operator(gram_means,cross_means,*,settings=None):
    """Unrestricted least-squares M across fixed instruments, with a rank gate."""
    settings=(settings or ConsistencySettings()).validate()
    G,H=np.asarray(gram_means,float),np.asarray(cross_means,float)
    if G.ndim!=3 or G.shape!=H.shape or G.shape[0]<2 or G.shape[1]<1 or G.shape[1]!=G.shape[2] or not np.isfinite(G).all() or not np.isfinite(H).all():
        raise ValueError('Aligned finite J x k x k moments required')
    G,H=_wide(G),_wide(H);k=G.shape[0]
    s=np.linalg.svd(G,compute_uv=False);rank=int(np.count_nonzero(s>settings.rank_tolerance*s[0])) if s[0]>0 else 0
    condition=float(s[0]/s[-1]) if s[-1]>0 else None
    result={'status':'not_fitted','operator':None,'residual_squared_norm':None,
            'gram_rank':rank,'gram_singular_values':s.tolist(),'gram_condition':condition}
    if rank<k:result['status']='rank_deficient';return result
    if condition>settings.maximum_condition:result['status']='ill_conditioned';return result
    M=np.linalg.lstsq(G.T,H.T,rcond=settings.rank_tolerance)[0].T
    residual=H-M@G
    result.update(status='ok_shared_projection',operator=M.tolist(),residual_squared_norm=float(np.square(residual).sum()))
    return result


def diagnose_common_operator(early,late,*,settings=None):
    """One time-pair diagnostic. Repeated lags need an explicit multiplicity plan."""
    settings=(settings or ConsistencySettings()).validate()
    G,H,diagnostic=clone_contributions(early,late,settings=settings)
    active=np.any(G!=0,axis=(1,2,3))|np.any(H!=0,axis=(1,2,3))
    G,H=G[active],H[active];n=len(G)
    result={'status':'not_fitted','settings':asdict(settings),**diagnostic,'active_clones':n,
        'inactive_rows_omitted':diagnostic['retained_clones']-n,'p_value':None,'statistic':None,
        'reject_common_operator_at_alpha':None,'bootstrap_statistics':[],
        'finite_sample_level_guaranteed':False,'biological_memory_identified':False,
        'physical_rates_identified':False,'method_novelty_established':False}
    if n<settings.minimum_active_clones:result['status']='insufficient_active_clones';return result
    Gbar,Hbar=G.mean(axis=0),H.mean(axis=0)
    fit=fit_shared_operator(Gbar,Hbar,settings=settings);result['shared_fit']=fit
    if fit['status']!='ok_shared_projection':result['status']=fit['status'];return result
    M=np.array(fit['operator']);statistic=n*fit['residual_squared_norm'];result['statistic']=statistic
    residual=H-np.einsum('ab,njbc->njac',M,G)
    residual_centered=residual-residual.mean(axis=0)
    gram_centered=G-Gbar;rng=np.random.default_rng(settings.bootstrap_seed)
    failures=0
    for _ in range(settings.bootstrap_replicates):
        weights=2*rng.integers(0,2,size=n)-1
        Gstar=Gbar+np.tensordot(weights,gram_centered,axes=(0,0))/n
        Hstar=np.einsum('ab,jbc->jac',M,Gstar)+np.tensordot(weights,residual_centered,axes=(0,0))/n
        sample=fit_shared_operator(Gstar,Hstar,settings=settings)
        if sample['status']!='ok_shared_projection':
            failures+=1;result['bootstrap_statistics'].append(None)
        else:result['bootstrap_statistics'].append(n*sample['residual_squared_norm'])
    result['bootstrap_failures']=failures
    if failures:result['status']='bootstrap_rank_or_condition_failure';return result
    if not diagnostic['sampling_declaration_supported']:
        result['status']='control_without_sampling_guarantee';return result
    p=(1+sum(t>=statistic for t in result['bootstrap_statistics']))/(settings.bootstrap_replicates+1)
    result.update(status='ok_asymptotic_wild_bootstrap_diagnostic',p_value=p,reject_common_operator_at_alpha=p<=settings.alpha)
    return result
