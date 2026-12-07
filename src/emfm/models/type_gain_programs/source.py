"""Source program-mass likelihood with type-specific gains of shared activities."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


class ProgramMassSource:
    def __init__(self, counts_by_type, names_by_type, *, alignment_semantics,
                 prior_strength=1., allow_fractional_counts=False):
        counts=[np.asarray(x,float) for x in counts_by_type]
        names=[[str(s) for s in group] for group in names_by_type]
        if (not counts or len(counts)!=len(names) or any(x.ndim!=2 or min(x.shape)<1 for x in counts)
                or any(x.shape[0]!=counts[0].shape[0] or x.shape[1]!=len(n) or len(set(n))!=len(n) for x,n in zip(counts,names))
                or any(not np.isfinite(x).all() or np.any(x<0) or np.any(x.sum(axis=0)<=0) for x in counts)
                or (not allow_fractional_counts and any(np.any(x!=np.rint(x)) for x in counts))
                or not np.isfinite(prior_strength) or prior_strength<=0):
            raise ValueError('Ragged actual program counts, unique context names and explicit fractional policy required')
        self.types=len(counts);self.programs=len(counts[0]);self.names=sorted(set.union(*(set(n) for n in names)))
        self.contexts=len(self.names);self.raw=np.zeros((self.types,self.programs,self.contexts));self.mask=np.zeros((self.types,self.contexts),bool)
        for k,(x,n) in enumerate(zip(counts,names)):
            for d,name in enumerate(n):
                j=self.names.index(name);self.raw[k,:,j]=x[:,d];self.mask[k,j]=True
        self.total=float(self.raw.sum())
        if not np.isfinite(self.total) or self.total<=0:raise ValueError('Finite positive original source RNA required')
        self.background=int(np.argmax(self.raw.sum(axis=(0,2))))
        self.active=np.array([m for m in range(self.programs) if m!=self.background],int);self.rank=len(self.active)
        pooled=self.raw.sum(axis=2)+.5;pooled/=pooled.sum(axis=1,keepdims=True)
        self.adjusted=self.raw+prior_strength*pooled[:,:,None]*self.mask[:,None,:]
        self.exposures=self.raw.sum(axis=1);self.adjusted_depth=self.adjusted.sum(axis=1)
        self.prior_strength=float(prior_strength);self.integer_input=all(np.all(x==np.rint(x)) for x in counts)
        self.allow_fractional_counts=bool(allow_fractional_counts)
        seen={0};changed=True
        while changed:
            previous=set(seen)
            for k,d in zip(*np.nonzero(self.mask)):
                if k in seen or self.types+d in seen:seen.update((k,self.types+d))
            changed=seen!=previous
        trusted=alignment_semantics in ('same_donor','known_input_RNA_mass')
        possible=(trusted and self.rank>0 and self.types>=2 and self.contexts>=3
                  and np.all(self.mask.sum(axis=1)>=2) and len(seen)==self.types+self.contexts
                  and int(self.mask.sum())>2*self.types+self.contexts-2)
        self.availability={'eligible':bool(possible),'alignment_semantics':alignment_semantics,
            'trusted_shared_condition':trusted,'connected_type_context_graph':len(seen)==self.types+self.contexts,
            'actual_contexts_by_type':names,'observed_type_context_pairs':int(self.mask.sum()),
            'rank_one_parameters_per_program_after_gauges':2*self.types+self.contexts-2,
            'reason':None if possible else 'unverified alignment, insufficient independent context constraints, or disconnected coverage',
            'missing_entries_are_observations':False,'technical_alignment_is_biological_donor_claim':False}

    def parameters(self):
        p=self.adjusted.sum(axis=2);p/=p.sum(axis=1,keepdims=True)
        c=np.log(p[:,self.active]/p[:,self.background,None])
        return c,np.ones((self.types,self.rank)),np.zeros((self.contexts,self.rank))

    def evaluate(self,c,b,t):
        c,b,t=[np.asarray(x,float) for x in (c,b,t)]
        if (c.shape!=(self.types,self.rank) or b.shape!=c.shape or t.shape!=(self.contexts,self.rank)
                or any(not np.isfinite(x).all() for x in (c,b,t))):raise ValueError('Finite aligned source intercept/gain/activity parameters required')
        logits=np.zeros_like(self.raw);logits[:,self.active,:]=c[:,:,None]+b[:,:,None]*t.T[None,:,:]
        logp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(logp)
        residual=(p*self.adjusted_depth[:,None,:]-self.adjusted)[:,self.active,:]/self.total
        value=-float(np.sum(self.adjusted*logp))/self.total
        return {'objective':value,'log_probability':logp,'probability':p,
                'gradient_c':residual.sum(axis=2),'gradient_b':np.einsum('kld,dl->kl',residual,t),
                'gradient_t':np.einsum('kld,kl->dl',residual,b)}

    def gauge(self,c,b,t):
        c,b,t=[np.array(x,float,copy=True) for x in (c,b,t)]
        mean=t.mean(axis=0);c+=b*mean[None,:];t-=mean[None,:]
        scale=np.sqrt(np.mean(b*b,axis=0));scale=np.where(scale>1e-14,scale,1.)
        sign=np.sign(b[np.argmax(np.abs(b),axis=0),np.arange(self.rank)]);sign=np.where(sign==0,1,sign)
        scale*=sign;b/=scale[None,:];t*=scale[None,:]
        return c,b,t

    def gain_rank(self,b,t):
        values=[];pairs=list(zip(*np.nonzero(self.mask)));expected=2*self.types+self.contexts-2
        for m in range(self.rank):
            j=np.zeros((len(pairs),2*self.types+self.contexts))
            for row,(k,d) in enumerate(pairs):j[row,k]=1;j[row,self.types+k]=t[d,m];j[row,2*self.types+d]=b[k,m]
            s=np.linalg.svd(j,compute_uv=False);rank=int(np.sum(s>max(1e-12,float(s.max(initial=0))*1e-8)))
            values.append({'program':int(self.active[m]),'rank':rank,'expected_after_two_gauges':expected,'singular_values':s,'locally_identified_up_to_gauges':rank==expected})
        return values


def _optimize(fun,start,max_iterations):
    history=[]
    def callback(x):history.append(float(fun(x)[0]))
    result=minimize(fun,np.asarray(start,float),jac=True,method='L-BFGS-B',callback=callback,
                    options={'maxiter':max_iterations,'ftol':1e-15,'gtol':1e-10,'maxls':50})
    return result,history


def fit_common(model,*,gains=None,max_iterations=3000,gradient_tolerance=1e-7):
    if type(max_iterations) is not int or max_iterations<1 or not np.isfinite(gradient_tolerance) or gradient_tolerance<=0:
        raise ValueError('Positive source optimizer budget and gradient threshold required')
    before=perf_counter();c,b,t=model.parameters();b=b if gains is None else np.asarray(gains,float)
    if b.shape!=c.shape or not np.isfinite(b).all():raise ValueError('Fixed finite source gain matrix required')
    if model.rank==0:
        a=model.evaluate(c,b,t)
        return {'converged':True,'status':'one_program_no_activity','c':c,'gains':b,'activities':t,
                'background':model.background,'active_programs':model.active,'objective':a['objective'],
                'probability':a['probability'],'gradient_max':0.,'objective_history':[a['objective']],
                'iterations':0,'seconds':perf_counter()-before}
    n=c.size
    def evaluate(v):
        cc=v[:n].reshape(c.shape);tt=np.vstack([v[n:].reshape(model.contexts-1,model.rank),np.zeros((1,model.rank))])
        answer=model.evaluate(cc,b,tt)
        return answer['objective'],np.r_[answer['gradient_c'].ravel(),answer['gradient_t'][:-1].ravel()]
    result,history=_optimize(evaluate,np.r_[c.ravel(),t[:-1].ravel()],max_iterations)
    c=result.x[:n].reshape(c.shape);t=np.vstack([result.x[n:].reshape(model.contexts-1,model.rank),np.zeros((1,model.rank))])
    a=model.evaluate(c,b,t);gradient=max(float(np.max(np.abs(a['gradient_c']),initial=0)),float(np.max(np.abs(a['gradient_t']),initial=0)))
    return {'converged':bool(gradient<=gradient_tolerance),'status':'fixed_gain_source_stationarity' if gradient<=gradient_tolerance else 'fixed_gain_source_not_stationary',
        'c':c,'gains':b,'activities':t,'background':model.background,'active_programs':model.active,
        'objective':a['objective'],'probability':a['probability'],'gradient_max':gradient,'objective_history':history,
        'optimizer_success':bool(result.success),'message':str(result.message),'iterations':int(result.nit),'seconds':perf_counter()-before}


def fit_type_gain(model,*,seed=0,max_outer_iterations=300,max_inner_iterations=1000,
                  gradient_tolerance=1e-7,objective_tolerance=1e-11):
    if (type(max_outer_iterations) is not int or max_outer_iterations<1 or type(max_inner_iterations) is not int
            or max_inner_iterations<1 or not np.isfinite([gradient_tolerance,objective_tolerance]).all()
            or min(gradient_tolerance,objective_tolerance)<=0):raise ValueError('Positive source budgets and tolerances required')
    began=perf_counter()
    if not model.availability['eligible']:return {'converged':False,'status':'source_gain_unavailable','availability':model.availability,'trials':[]}
    common=fit_common(model,max_iterations=max_inner_iterations,gradient_tolerance=gradient_tolerance)
    c0,b0,t0=common['c'],common['gains'],common['activities']
    smooth=model.adjusted/(model.adjusted_depth[:,None,:]+(~model.mask)[:,None,:])
    odds=np.zeros((model.types,model.rank,model.contexts))
    for k in range(model.types):
        observed=model.mask[k];log=np.log(smooth[k][:,observed])
        odds[k][:,observed]=log[model.active]-log[model.background,None,:]
    cs=c0.copy();bs=b0.copy();ts=t0.copy()
    for m in range(model.rank):
        matrix=odds[:,m,:].copy()
        for k in range(model.types):
            cs[k,m]=matrix[k,model.mask[k]].mean();matrix[k,model.mask[k]]-=cs[k,m]
            matrix[k,~model.mask[k]]=0
        u,s,v=np.linalg.svd(matrix,full_matrices=False);bs[:,m]=u[:,0];ts[:,m]=s[0]*v[0]
    rng=np.random.default_rng(seed);random_b=rng.normal(size=b0.shape);random_t=rng.normal(scale=.1,size=t0.shape)
    candidates=[];trials=[]
    for name,initial in [('common', (c0,b0,t0)),('source_log_odds_SVD_init_only',(cs,bs,ts)),('random',(c0,random_b,random_t))]:
        before=perf_counter();c,b,t=model.gauge(*initial);a=model.evaluate(c,b,t);history=[a['objective']];passed=False;inner=[]
        for iteration in range(max_outer_iterations):
            n=c.size
            def cb(v):
                answer=model.evaluate(v[:n].reshape(c.shape),v[n:].reshape(b.shape),t)
                return answer['objective'],np.r_[answer['gradient_c'].ravel(),answer['gradient_b'].ravel()]
            result,_=_optimize(cb,np.r_[c.ravel(),b.ravel()],max_inner_iterations);c=result.x[:n].reshape(c.shape);b=result.x[n:].reshape(b.shape)
            def tt(v):
                answer=model.evaluate(c,b,v.reshape(t.shape));return answer['objective'],answer['gradient_t'].ravel()
            second,_=_optimize(tt,t.ravel(),max_inner_iterations);t=second.x.reshape(t.shape)
            c,b,t=model.gauge(c,b,t);new=model.evaluate(c,b,t)
            if not np.isfinite(new['objective']) or new['objective']>history[-1]+1e-11:raise FloatingPointError('Conditional source logit updates must be monotone')
            gradient=max(float(np.max(np.abs(new[k]),initial=0)) for k in ['gradient_c','gradient_b','gradient_t'])
            difference=abs(history[-1]-new['objective']);history.append(new['objective']);a=new
            inner.append({'intercept_gain_iterations':int(result.nit),'activity_iterations':int(second.nit)})
            if gradient<=gradient_tolerance and difference<=objective_tolerance:passed=True;break
        trials.append({'start':name,'converged':passed,'iterations':iteration+1,'objective':a['objective'],
            'gradient_max':gradient,'objective_history':history,'inner_iterations':inner,'seconds':perf_counter()-before})
        candidates.append((a['objective'],passed,name,c,b,t,a))
    _,passed,name,c,b,t,a=min([x for x in candidates if x[1]] or candidates,key=lambda x:x[0])
    ranks=model.gain_rank(b,t)
    return {'converged':bool(passed),'status':'type_gain_source_stationarity' if passed else 'type_gain_source_not_stationary',
            'c':c,'gains':b,'activities':t,'background':model.background,'active_programs':model.active,
            'objective':a['objective'],'probability':a['probability'],'selected_start':name,'trials':trials,
            'source_gain_local_rank':ranks,'locally_identified_source_gains':all(r['locally_identified_up_to_gauges'] for r in ranks),
            'availability':model.availability,'seconds':perf_counter()-began,'global_optimum_claim':False}


def predict_source(model,fit,validation_by_type,names_by_type):
    other=ProgramMassSource(validation_by_type,names_by_type,alignment_semantics=model.availability['alignment_semantics'],
                            prior_strength=model.prior_strength,allow_fractional_counts=model.allow_fractional_counts)
    if other.names!=model.names or not np.array_equal(other.mask,model.mask):raise ValueError('Exact frozen source axes required')
    p=np.asarray(fit['probability'],float)
    observed=np.broadcast_to(model.mask[:,None,:],model.raw.shape)
    if p.shape!=model.raw.shape or np.any(p[observed]<=0) or not np.isfinite(p).all():raise ValueError('Positive frozen observed source probability required')
    logp=np.zeros_like(p);np.log(p,out=logp,where=observed)
    losses=-np.sum(other.raw*logp,axis=(1,2));totals=other.raw.sum(axis=(1,2))
    return {'program_NLL_per_RNA':float(losses.sum()/other.total),'type_equal_program_NLL':float(np.mean(losses/totals)),
            'NLL_by_type':losses/totals,'validation_RNA':other.total,'validation_used_for_learning':False,
            'same_training_partition_for_all_methods':True,'gene_selection_was_not_split_nested':True}


def gain_permutation(gains,*,seed):
    b=np.asarray(gains,float);rng=np.random.default_rng(seed);permutation=rng.permutation(len(b))
    if np.array_equal(permutation,np.arange(len(b))):permutation=np.roll(permutation,1)
    shuffled=b[permutation].copy();norm=np.sum(b*b,axis=0)
    coefficient=np.divide(np.sum(b*shuffled,axis=0),norm,out=np.zeros_like(norm),where=norm>0)
    residual=np.linalg.norm(shuffled-b*coefficient[None,:],axis=0)
    valid=bool(np.any(residual>1e-8*np.maximum(1,np.linalg.norm(shuffled,axis=0))))
    return shuffled,{'permutation':permutation,'not_scale_sign_equivalent_for_at_least_one_program':valid,
                    'program_residual_norm':residual,'not_every_permutation_is_a_valid_negative_control':True}
