"""Change within-source expression while conserving realized RNA contributions."""
import hashlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def seed_for(seed, *identity):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,(seed,*identity))).encode()).digest()[:8],'big')


def normalized_counts(counts, pseudocount):
    x=np.asarray(counts,float)
    if (x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all() or np.any(x<0)
            or np.any(x!=np.rint(x)) or np.any(x.sum(axis=0)<=0)
            or not np.isfinite(pseudocount) or pseudocount<=0):
        raise ValueError('Observed supported gene-by-type counts and explicit positive smoothing required')
    return (x+pseudocount)/(x+pseudocount).sum(axis=0)


def _profile(value, *, positive):
    p=np.asarray(value,float)
    if (p.ndim!=2 or min(p.shape)<1 or not np.isfinite(p).all()
            or np.any(p<=0 if positive else p<0)
            or not np.allclose(p.sum(axis=0),1,atol=1e-10,rtol=0)):
        raise ValueError('Aligned normalized gene-by-source probability columns required')
    return p


def tilt(base, direction, strength):
    base=_profile(base,positive=True);h=np.asarray(direction,float)
    if (h.shape!=base.shape or not np.isfinite(h).all()
            or not np.isfinite(strength) or strength<0):
        raise ValueError('Aligned finite expression direction and nonnegative strength required')
    if strength==0:
        return base.copy(),np.zeros(base.shape[1])
    logp=np.log(base)+strength*h
    logz=logsumexp(logp,axis=0)
    return np.exp(logp-logz[None,:]),logz


def allocate_counts(total, fractions):
    q=np.asarray(fractions,float)
    if (type(total) is not int or not 0<=total<2**53 or q.ndim!=1 or not len(q)
            or not np.isfinite(q).all() or np.any(q<0) or abs(q.sum()-1)>1e-12):
        raise ValueError('Exact nonnegative integer depth and normalized source fractions required')
    expected=total*q;result=np.floor(expected).astype(np.int64)
    remaining=total-int(result.sum())
    if not 0<=remaining<len(q):
        raise ValueError('Floating-point allocation cannot establish exact count conservation')
    order=np.argsort(-(expected-result),kind='stable')
    result[order[:remaining]]+=1
    if int(result.sum())!=total:
        raise FloatingPointError('Integer source counts must exactly conserve depth')
    return result


def component_counts(type_counts, component_types):
    n=np.asarray(type_counts);k=np.asarray(component_types)
    if (n.ndim!=1 or k.ndim!=1 or not len(n) or not len(k)
            or not np.issubdtype(n.dtype,np.integer) or np.any(n<0)
            or not np.issubdtype(k.dtype,np.integer)
            or not np.array_equal(np.unique(k),np.arange(len(n)))):
        raise ValueError('Integer type budgets and complete original component-to-type mapping required')
    result=np.zeros(len(k),np.int64)
    for label,number in enumerate(n):
        indices=np.flatnonzero(k==label)
        result[indices]=allocate_counts(int(number),np.full(len(indices),1/len(indices)))
    return result


def draw_counts(probabilities, budgets, *, seed):
    p=_profile(probabilities,positive=False);n=np.asarray(budgets)
    if (n.shape!=(p.shape[1],) or not np.issubdtype(n.dtype,np.integer) or np.any(n<0)
            or n.sum()<=0):
        raise ValueError('Actual integer contribution for each generating source required')
    columns=[np.random.default_rng(np.random.SeedSequence([seed,j])).multinomial(int(number),p[:,j])
             for j,number in enumerate(n)]
    result=np.column_stack(columns)
    if not np.array_equal(result.sum(axis=0),n):
        raise FloatingPointError('Realized source RNA contributions changed')
    return result


def weighted_kl(base, changed, fractions):
    a=_profile(base,positive=True);b=_profile(changed,positive=False);q=np.asarray(fractions,float)
    if (a.shape!=b.shape or q.shape!=(a.shape[1],) or not np.isfinite(q).all()
            or np.any(q<0) or abs(q.sum()-1)>1e-12):
        raise ValueError('Aligned source probabilities and actual RNA fractions required')
    positive=b>0;terms=np.zeros_like(b)
    terms[positive]=b[positive]*(np.log(b[positive])-np.log(a[positive]))
    value=float(terms.sum(axis=0)@q)
    if value < -1e-10:
        raise FloatingPointError('KL divergence cannot be negative')
    return max(0.,value)


def match_direction(base, direction, fractions, target, *, tolerance, maximum_scale):
    if (not np.isfinite([target,tolerance,maximum_scale]).all() or target<0
            or tolerance<=0 or maximum_scale<=0):
        raise ValueError('Explicit finite matching target and positive search bounds required')
    if target==0:
        return {'qualified':True,'probability':_profile(base,positive=True).copy(),'scale':0.,'KL':0.}
    def divergence(t):return weighted_kl(base,tilt(base,direction,t)[0],fractions)
    right=min(1.,maximum_scale)
    while right<maximum_scale and divergence(right)<target:
        right=min(maximum_scale,2*right)
    end=divergence(right)
    if end<target:
        return {'qualified':False,'status':'matched_direction_cannot_reach_target',
                'target_KL':target,'maximum_scale':right,'maximum_KL':end}
    scale=float(brentq(lambda t:divergence(t)-target,0,right,xtol=tolerance,rtol=1e-12))
    probability,_=tilt(base,direction,scale);actual=weighted_kl(base,probability,fractions)
    if abs(actual-target)>max(tolerance,1e-8*target):
        return {'qualified':False,'status':'KL_matching_tolerance_failed','target_KL':target,'actual_KL':actual}
    return {'qualified':True,'probability':probability,'scale':scale,'KL':actual}


def shuffle_direction(direction,strata,*,seed):
    h=np.asarray(direction,float);s=np.asarray(strata)
    if h.ndim!=2 or s.shape!=(len(h),) or not np.isfinite(h).all():
        raise ValueError('Source-only strata aligned to gene expression directions required')
    rng=np.random.default_rng(seed);indices=np.arange(len(h))
    for label in np.unique(s):
        selected=np.flatnonzero(s==label);indices[selected]=rng.permutation(selected)
    # A single gene permutation preserves the measured cross-type direction vectors.
    return h[indices].copy(),indices


def make_queries(reference, labels, control, stimulated, type_fractions, total, strata, settings, identity):
    """Generator-only inputs never enter the inference context."""
    r=np.asarray(reference,float)
    if r.ndim!=3:
        raise ValueError('Original full gene/type/source reference tensor required')
    flat=r.reshape(len(r),-1);_profile(flat,positive=True)
    z=np.asarray(labels)
    if (z.shape!=(len(r),) or not np.issubdtype(z.dtype,np.integer)
            or not np.array_equal(np.unique(z),np.arange(settings['program_groups']))):
        raise ValueError('Complete original fixed hard programs required')
    k,d=r.shape[1:];types=np.repeat(np.arange(k),d)
    n_type=allocate_counts(total,type_fractions);n_component=component_counts(n_type,types)
    truth=n_type/total;component_truth=n_component/total
    base=normalized_counts(control,settings['pseudocount'])
    endpoint=normalized_counts(stimulated,settings['pseudocount'])
    if base.shape!=(len(r),k):raise ValueError('Independent measured type profiles must match original panel/types')
    paired=np.log(endpoint)-np.log(base)
    rng=np.random.default_rng(seed_for(settings['seed'],identity,'stress-directions'))
    common=rng.normal(size=settings['program_groups']);common-=common.mean();common/=np.std(common)
    specific=rng.normal(size=(settings['program_groups'],k));specific-=specific.mean(axis=1,keepdims=True)
    conflict=np.zeros(len(r))
    for m in range(settings['program_groups']):
        selected=np.flatnonzero(z==m);values=rng.permutation(np.arange(len(selected))%2)*2.-1
        conflict[selected]=values-values.mean()
    shared=np.repeat(common[z,None],k*d,axis=1)
    type_specific=shared+np.repeat(specific[z],d,axis=1)
    incoherent=shared+conflict[:,None]
    arrays={'reference':r,'labels':z,'control_counts':control,'stimulated_counts':stimulated,
            'paired_direction':paired,'shared_direction':shared,'type_specific_direction':type_specific,
            'conflict_direction':incoherent,'type_counts':n_type,'component_counts':n_component}
    queries=[]
    for noise in settings['noise_seeds']:
        shuffled,indices=shuffle_direction(paired,strata,seed=seed_for(settings['seed'],identity,'shuffle',noise))
        arrays['shuffle_indices_'+str(noise)]=indices
        for scenario in settings['scenarios']:
            independent=scenario in ('heldout_paired','heldout_shuffled_matched')
            p0,budget=(base,n_type) if independent else (flat,n_component)
            weights=truth if independent else component_truth
            count_seed=seed_for(settings['seed'],identity,'heldout_counts' if independent else 'reference_counts',noise)
            for delta in settings['strengths']:
                metadata={'scenario':scenario,'strength':delta,'noise_seed':noise,
                          'actual_type_counts':n_type.tolist(),'truth':truth.tolist(),
                          'total_RNA_count':total,'generator_qualified':True,
                          'count_seed':count_seed,'shared_model_control':scenario=='shared_program_control',
                          'independent_measured_endpoint':independent,'magnitude_matched':scenario=='heldout_shuffled_matched'}
                if scenario=='heldout_shuffled_matched':
                    metadata['permutation_moved_genes']=int(np.sum(indices!=np.arange(len(indices))))
                    target=weighted_kl(base,tilt(base,paired,delta)[0],truth)
                    matched=match_direction(base,shuffled,truth,target,tolerance=settings['KL_match_tolerance'],
                                            maximum_scale=settings['KL_maximum_scale'])
                    metadata.update({key:value for key,value in matched.items() if key!='probability'})
                    if not matched['qualified']:
                        metadata.update(generator_qualified=False,counts=None)
                        queries.append(metadata);continue
                    changed=matched['probability'];metadata['matched_scale']=matched['scale']
                else:
                    direction={'heldout_paired':paired,'shared_program_control':shared,
                               'type_specific_program_failure':type_specific,'within_program_conflict_failure':incoherent}[scenario]
                    changed,_=tilt(p0,direction,delta)
                generated=draw_counts(changed,budget,seed=count_seed)
                realized=generated.sum(axis=0)
                marginal=realized if independent else np.bincount(types,weights=realized,minlength=k)
                if not np.array_equal(marginal,n_type):raise FloatingPointError('Actual type RNA truth must be fixed at every strength')
                y=generated.sum(axis=1)
                metadata.update(counts=y,generator_status='fixed_actual_RNA_counts_passed',expression_KL=weighted_kl(p0,changed,weights),
                                counts_sha256=hashlib.sha256(np.asarray(y,dtype='<i8').tobytes()).hexdigest())
                queries.append(metadata)
    return queries,arrays
