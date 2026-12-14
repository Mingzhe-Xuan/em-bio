"""Profile shared gene-group amplitudes, retaining post-response RNA truth."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize


class ProgramProfile:
    def __init__(self,counts,reference,groups,*,allow_fractional_counts=False):
        self.counts=np.asarray(counts,float);r=np.asarray(reference,float);g=np.asarray(groups)
        if (self.counts.ndim!=1 or not np.isfinite(self.counts).all() or np.any(self.counts<0) or (not allow_fractional_counts and np.any(self.counts!=np.rint(self.counts))) or self.counts.sum()<=0
            or r.ndim not in (2,3) or r.shape[0]!=len(self.counts) or not np.isfinite(r).all() or np.any(r<=0)
            or not np.allclose(r.sum(axis=0),1.,atol=1e-10,rtol=0) or g.shape!=self.counts.shape
            or not np.issubdtype(g.dtype,np.integer) or not np.array_equal(np.unique(g),np.arange(len(np.unique(g))))):
            raise ValueError('Original integer counts, positive normalized references and contiguous gene groups required')
        self.biological_types=r.shape[1];self.templates=r.shape[2] if r.ndim==3 else 1
        self.reference=r.reshape(len(r),-1);self.components=self.reference.shape[1];self.groups=g.copy();self.total=float(self.counts.sum());self.f=self.counts/self.total
        self.group_reference=np.zeros((len(np.unique(g)),self.components));np.add.at(self.group_reference,g,self.reference)
        self.group_fraction=np.bincount(g,weights=self.f,minlength=len(self.group_reference))

    def evaluate(self,weights):
        w=np.asarray(weights,float)
        if w.shape!=(self.components,) or not np.isfinite(w).all() or np.any(w<0) or abs(w.sum()-1)>1e-8:raise ValueError('Feasible component simplex required')
        mean=self.reference@w;mass=self.group_reference@w
        objective=-float(self.f@np.log(mean)-self.group_fraction@np.log(mass))
        gradient=-self.reference.T@(self.f/mean)+self.group_reference.T@(self.group_fraction/mass)
        amplitude=self.group_fraction/mass;yield_by_component=amplitude@self.group_reference
        post=w*yield_by_component
        probability=amplitude[self.groups]*mean
        conditional=mean/mass[self.groups]
        positive=self.counts>0
        full_nll=-float(self.f[positive]@np.log(probability[positive]))
        return {'objective':objective,'gradient':gradient,'stationarity_gap':max(0.,float(gradient@w-gradient.min())),
            'group_amplitudes':amplitude,'component_yields':yield_by_component,'post_response_weights':post,
            'type_RNA_weights':post.reshape(self.biological_types,self.templates).sum(axis=1),'probability':probability,
            'conditional_probabilities':conditional,'full_profiled_NLL':full_nll,'mean':mean,'group_mass':mass}

    def local_type_identification(self,weights):
        answer=self.evaluate(weights);r=self.reference;b=self.group_reference;g=self.groups
        derivative=(r[:,:-1]-r[:,-1,None]-answer['conditional_probabilities'][:,None]*(b[g,:-1]-b[g,-1,None]))/answer['group_mass'][g,None]
        design=derivative*np.sqrt(self.group_fraction[g]/answer['conditional_probabilities'])[:,None]
        _,singular,right=np.linalg.svd(design,full_matrices=design.shape[0]<design.shape[1])
        threshold=max(float(np.max(singular,initial=0))*1e-8,1e-12);rank=int(np.sum(singular>threshold));null=right[rank:]
        # Post-response RNA shares vary with both weights and profiled type yields.
        w=np.asarray(weights);mass=answer['group_mass'];a=answer['group_amplitudes'];z=answer['component_yields']
        derivative_yield=-b.T@((self.group_fraction/mass**2)[:,None]*(b[:,:-1]-b[:,-1,None]))
        tangent=np.vstack([np.eye(self.components-1),-np.ones(self.components-1)])
        post_derivative=z[:,None]*tangent+w[:,None]*derivative_yield
        aggregation=np.eye(self.biological_types)[np.arange(self.components)//self.templates].T
        coupling=aggregation@post_derivative@null.T;norm=float(np.linalg.norm(coupling))
        return {'conditional_rank':rank,'component_parameters':self.components-1,'singular_values':singular,
            'post_RNA_type_nullspace_coupling_norm':norm,'locally_type_identified':norm<=1e-7,
            'full_source_weight_identification':rank==self.components-1,'prior_used_for_identification':False,
            'ambient_boundary_and_global_identification_not_certified':True}


def evaluate_slsqp_trial(prepared, weights):
    """Extend the conditional likelihood to positive-mass trial coordinates."""
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    if (not np.isfinite(w).all() or not np.isfinite(total) or total <= 0
            or np.min(w) < -1e-10):
        return prepared.evaluate(w)
    if abs(total - 1) <= 1e-8 and np.all(w >= 0):
        return prepared.evaluate(w)
    # The conditional likelihood is invariant to common rescaling. SLSQP
    # can evaluate before restoring equality, or report roundoff at a bound.
    clipped = np.maximum(w, 0)
    mass = float(clipped.sum())
    normalized = clipped / mass
    answer = prepared.evaluate(normalized)
    gradient = answer['gradient']
    return {**answer, 'gradient': (gradient - gradient @ normalized) / mass}


def fit_program_profile(prepared,starts,*,max_iterations=2000,score_tolerance=1e-6,
                        safe_trial_evaluation=False):
    started=perf_counter();trials=[];candidates=[]
    if not starts:raise ValueError('Explicit frozen initializations required')
    def evaluate_trial(w):
        if safe_trial_evaluation:
            return evaluate_slsqp_trial(prepared, w)
        return prepared.evaluate(w)
    for index,start in enumerate(starts):
        initial=np.asarray(start,float);initial_answer=prepared.evaluate(initial);history=[];before=perf_counter()
        def objective(w):
            answer=evaluate_trial(w);return answer['objective'],answer['gradient']
        def callback(w):history.append(evaluate_trial(w)['objective'])
        result=minimize(objective,initial,jac=True,method='SLSQP',bounds=[(0.,1.)]*prepared.components,
            constraints=[{'type':'eq','fun':lambda w:float(w.sum()-1),'jac':lambda w:np.ones(prepared.components)}],
            callback=callback,options={'ftol':1e-14,'maxiter':max_iterations})
        raw=np.asarray(result.x);feasible=np.isfinite(raw).all() and np.min(raw)>=-1e-10 and abs(raw.sum()-1)<=1e-8
        if feasible:
            w=np.maximum(raw,0);w/=w.sum();answer=prepared.evaluate(w)
            passed=answer['stationarity_gap']<=score_tolerance and answer['objective']<=initial_answer['objective']+1e-11
            candidates.append((answer['objective'],w,answer,passed,index))
        else:answer={};passed=False
        trials.append({'start_index':index,'optimizer_success':bool(result.success),'message':str(result.message),'iterations':int(result.nit),
            'objective_evaluations':int(result.nfev),'seconds':perf_counter()-before,'feasible':bool(feasible),'stationarity_passed':bool(passed),
            'objective':answer.get('objective'),'stationarity_gap':answer.get('stationarity_gap'),'objective_history':history})
    if not candidates:raise RuntimeError('All fixed starts infeasible')
    certified=[row for row in candidates if row[3]];_,w,answer,passed,selected=min(certified or candidates,key=lambda row:row[0])
    rank=prepared.local_type_identification(w);valid=bool(passed and rank['locally_type_identified'])
    return {'weights':answer['type_RNA_weights'],'joint_weights':answer['post_response_weights'].reshape(prepared.biological_types,prepared.templates),
        'pre_response_component_weights':w,'group_amplitudes':answer['group_amplitudes'],'component_yields':answer['component_yields'],
        'converged':valid,'status':'stationarity_and_type_rank_passed' if valid else 'failed_stationarity_or_type_rank',
        'stationarity_gap':answer['stationarity_gap'],'conditional_objective_per_read':answer['objective'],
        'negative_log_score_per_read':answer['full_profiled_NLL'],'trials':trials,'starts':starts,'selected_start':selected,
        'seconds':perf_counter()-started,'global_optimum_certified':False,'fraction_definition':'original post-response panel UMI/RNA-source shares',
        'novel_likelihood_claim':False,**rank}
