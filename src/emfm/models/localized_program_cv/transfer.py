"""Training-only fits and correctly scaled predictions for different gene panels."""
from time import perf_counter
import numpy as np
from emfm.models.program_profile import ProgramProfile,fit_program_profile
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings


def transfer_parameters(reference,train_positions,pre_response_train,amplitudes):
    r=np.asarray(reference,float).reshape(len(reference),-1);positions=np.asarray(train_positions);u=np.asarray(pre_response_train,float);a=np.asarray(amplitudes,float)
    if (positions.ndim!=1 or not np.issubdtype(positions.dtype,np.integer) or len(positions)==0 or len(np.unique(positions))!=len(positions)
        or np.any(positions<0) or np.any(positions>=len(r)) or u.shape!=(r.shape[1],) or np.any(u<0) or not np.isfinite(u).all()
        or abs(u.sum()-1)>1e-8 or a.ndim!=1 or not np.isfinite(a).all() or np.any(a<0)):
        raise ValueError('Explicit unique training genes, feasible fitted weights and amplitudes required')
    mass=r[positions].sum(axis=0)
    if np.any(mass<=0):raise ValueError('Every source column needs positive training-panel mass')
    global_u=u/mass;global_u/=global_u.sum()
    return {'global_pre_response_weights':global_u,'amplitudes':a.copy(),'training_reference_column_masses':mass,
        'amplitude_scale_is_common_gauge':True,'validation_counts_used':False}


def fit_training_models(counts_train,reference,train_positions,partitions,*,seed,settings=None,seed_floor=1e-8,record_fit=None):
    started=perf_counter();settings=settings or ProgramFitSettings();r=np.asarray(reference,float);positions=np.asarray(train_positions)
    if (r.ndim!=3 or not np.isfinite(r).all() or np.any(r<=0) or not np.allclose(r.sum(axis=0),1.,atol=1e-10,rtol=0)
        or positions.ndim!=1 or not np.issubdtype(positions.dtype,np.integer) or len(np.unique(positions))!=len(positions)
        or np.any(positions<0) or np.any(positions>=len(r)) or len(positions)==0 or len(counts_train)!=len(positions)):
        raise ValueError('Original reference and explicit training-only counts/positions required')
    masses=r[positions].sum(axis=0)
    full_panel=len(positions)==len(r) and np.array_equal(np.sort(positions),np.arange(len(r)))
    normalized=r[positions] if full_panel else r[positions]/masses[None,:,:]
    ProgramProfile(counts_train,normalized,np.zeros(len(positions),dtype=int))
    models={};events=[]
    def emit(name,fit,before,partition):
        event={'candidate':name,'fit':fit,'attempt_wall_seconds':perf_counter()-before,'training_gene_count':len(positions),'validation_counts_used_for_fit':False}
        events.append(event)
        if record_fit is not None:record_fit(event)
        if fit.get('converged'):
            u=np.asarray(fit.get('pre_response_component_weights',fit['joint_weights'])).reshape(-1)
            a=np.asarray(fit.get('group_amplitudes',[1.]))
            models[name]={'fit':fit,'partition':np.asarray(partition),**transfer_parameters(r,positions,u,a)}
        else:models[name]={'fit':fit,'partition':np.asarray(partition),'failed':True}
    stable=np.zeros(len(r),dtype=int);before=perf_counter()
    try:raw=fit_strict_free(TemplateGeneContext(counts_train,normalized,np.empty((len(positions),0))),settings=settings)
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:raw={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
    emit('stable',raw,before,stable)
    starts=None
    if raw.get('converged'):
        free=np.maximum(np.asarray(raw['joint_weights']).reshape(-1),seed_floor);free/=free.sum()
        starts=[np.full(len(free),1/len(free)),free,np.random.default_rng(seed).dirichlet(np.ones(len(free)))]
    for name,partition in partitions.items():
        if name=='stable':continue
        before=perf_counter()
        try:
            if starts is None:raise RuntimeError('Training-only strict seed unavailable')
            partition=np.asarray(partition)
            if partition.shape!=(len(r),):raise ValueError('Full source gene partition required')
            fit=fit_program_profile(ProgramProfile(counts_train,normalized,partition[positions]),starts,max_iterations=settings.max_iterations,score_tolerance=settings.score_tolerance)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
        emit(name,fit,before,partition)
    return models,{'events':events,'seconds':perf_counter()-started,'training_only':True,'starts':starts}


def heldout_score(counts_validation,reference,positions,model):
    y=np.asarray(counts_validation,float);r=np.asarray(reference,float).reshape(len(reference),-1);positions=np.asarray(positions)
    if (positions.ndim!=1 or not np.issubdtype(positions.dtype,np.integer) or len(np.unique(positions))!=len(positions)
        or np.any(positions<0) or np.any(positions>=len(r)) or y.shape!=positions.shape or not np.isfinite(y).all() or np.any(y<0) or np.any(y!=np.rint(y))):raise ValueError('Raw validation counts on explicit held-out genes required')
    if model.get('failed') or not model['fit']['converged']:return {'fit_converged':False,'score_status':'training_fit_failed','validation_counts':int(y.sum()),'loss_sum':None}
    unnormalized=(r[positions]@model['global_pre_response_weights'])*model['amplitudes'][model['partition'][positions]]
    if not np.isfinite(unnormalized).all() or np.any(unnormalized<0):raise ValueError('Invalid transferred probabilities')
    positive=y>0;total=float(unnormalized.sum())
    if y.sum()==0:return {'fit_converged':True,'score_status':'empty_validation_counts','validation_counts':0,'loss_sum':0.}
    if total<=0 or np.any(unnormalized[positive]==0):return {'fit_converged':True,'score_status':'infinite_proper_loss','validation_counts':int(y.sum()),'loss_sum':None,'probabilities_clipped':False}
    p=unnormalized/total
    return {'fit_converged':True,'score_status':'finite','validation_counts':int(y.sum()),'loss_sum':-float(y[positive]@np.log(p[positive])),
        'probabilities_clipped':False,'validation_amplitudes_refitted':False}
