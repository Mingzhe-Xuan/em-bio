"""Type-only EM and same-family direct fitting with explicit local gates."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from emfm.models.affine_reference_cone import fit_affine_cone


def _compact_inner(value):
    result={k:v for k,v in value.items() if k!='type_contributions'};cert=result.get('final_linear_certificate')
    if cert and 'dual_nonnegative_cone_multipliers' in cert:
        cert=dict(cert);dual=cert.pop('dual_nonnegative_cone_multipliers');ix=np.flatnonzero(dual!=0)
        cert['sparse_cone_dual']={'length':len(dual),'indices':ix,'values':dual[ix]};result['final_linear_certificate']=cert
    result['fraction_definition']='conditional profile objective only, not biological composition'
    return result


def _repair_theta(theta):
    t=np.asarray(theta,float).copy()
    if t.ndim!=1 or not np.isfinite(t).all() or np.min(t)<-1e-9 or abs(t.sum()-1)>1e-7:raise ValueError('Numerically feasible type simplex required')
    t=np.maximum(t,0.);t/=t.sum();return t


def _one(model,theta,x,solver,settings):
    started=perf_counter();theta=_repair_theta(theta);x,repair=model.context.repair(x);initial=model.evaluate(theta,x)
    history=[initial['objective']];trials=[];em=[];stop='iteration_budget';conditional=None
    if solver=='direct':
        k=model.types;threshold=1e-12;extension_calls=0
        def objective(vector):
            nonlocal extension_calls
            t,c=vector[:k],vector[k:];phi=model.profiles(c);p=phi@t;small=p<threshold;extension_calls+=int(np.any(small))
            value=np.empty(len(p));derivative=np.empty(len(p));value[~small]=-np.log(p[~small]);derivative[~small]=-1/p[~small]
            delta=(p[small]-threshold)/threshold;value[small]=-np.log(threshold)-delta+.5*delta**2;derivative[small]=(-1+delta)/threshold
            weighted=model.frequency*derivative;cx=np.einsum('k,kgr->gr',t,model.profile_design.reshape(k,model.genes,-1))
            return float(model.frequency@value),np.r_[phi.T@weighted,cx.T@weighted]
        n=model.context.dimension;before=perf_counter()
        result=minimize(objective,np.r_[theta,x],jac=True,method='SLSQP',bounds=[(0.,1.)]*k+[(None,None)]*n,
            constraints=[{'type':'eq','fun':lambda z:float(z[:k].sum()-1),'jac':lambda z:np.r_[np.ones(k),np.zeros(n)]},
                {'type':'eq','fun':lambda z:float(model.context.mass@z[k:]-1),'jac':lambda z:np.r_[np.zeros(k),model.context.mass]},
                {'type':'ineq','fun':lambda z:model.context.constraint@z[k:],'jac':lambda z:np.column_stack([np.zeros((len(model.context.constraint),k)),model.context.constraint])}],
            options={'ftol':1e-14,'maxiter':settings['max_direct_iterations']})
        raw=np.asarray(result.x);trial={'optimizer_success':bool(result.success),'message':str(result.message),'iterations':int(result.nit),'evaluations':int(result.nfev),
            'seconds':perf_counter()-before,'extension_evaluations':extension_calls,'raw_final':[float(v) if np.isfinite(v) else str(float(v)) for v in raw],'accepted':False}
        try:
            new_theta=_repair_theta(raw[:k]);new_x,xrepair=model.context.repair(raw[k:]);answer=model.evaluate(new_theta,new_x)
            trial.update(context_repair=xrepair,proper_objective=answer['objective'])
            if answer['objective']<=history[-1]+1e-11:theta,x=new_theta,new_x;history.append(answer['objective']);trial['accepted']=True
        except (ValueError,FloatingPointError) as exc:trial['rejection']=str(exc)
        trials.append(trial);stop='direct_proposal_complete'
    elif solver=='em':
        for iteration in range(settings['max_em_iterations']):
            old=model.evaluate(theta,x);allocation=old['allocation'];new_theta=allocation.sum(axis=0);new_theta/=new_theta.sum()
            prepared=model.context.with_counts(allocation.T.reshape(-1),allow_fractional_counts=True)
            q_before=prepared.evaluate(x)['objective']
            inner=fit_affine_cone(prepared,initial_span_coordinates=x,max_iterations=settings['max_direct_iterations'],score_tolerance=settings['inner_tolerance'],
                max_fw_steps=settings['max_inner_fw_steps'],certificate_norm_bound='sharp')
            step={'iteration':iteration,'type_RNA_totals':allocation.sum(axis=0),'conditional_Q_loss_before':q_before,'inner':_compact_inner(inner)}
            em.append(step)
            if not inner['converged']:stop='conditional_M_gate_failed';break
            new_x=np.asarray(inner['span_coordinates']);q_after=prepared.evaluate(new_x)['objective'];new=model.evaluate(new_theta,new_x)
            step.update(conditional_Q_loss_after=q_after,observed_loss_after=new['objective'])
            if q_after>q_before+1e-11 or new['objective']>history[-1]+1e-10:stop='EM_monotonicity_failed';break
            theta,x=new_theta,new_x;history.append(new['objective']);conditional=model.stationarity(theta,x)
            if (conditional['context_certificate_valid'] and conditional['theta_gap']<=settings['score_tolerance']
                and conditional['context_gap']<=settings['score_tolerance'] and abs(history[-1]-history[-2])<=settings['objective_tolerance']):stop='EM_stationarity_passed';break
    else:raise ValueError('Same-family direct or type-only EM solver required')
    final=model.evaluate(theta,x);stationarity=model.stationarity(theta,x);identification=model.local_type_identification(theta,x)
    passed=bool(stationarity['context_certificate_valid'] and stationarity['theta_gap']<=settings['score_tolerance'] and stationarity['context_gap']<=settings['score_tolerance'] and identification['local_type_identified'])
    if solver=='em':passed=bool(passed and all(s['inner']['converged'] for s in em) and len(history)>1 and abs(history[-1]-history[-2])<=settings['objective_tolerance'] and stop!='EM_monotonicity_failed')
    cert=dict(stationarity['context_linear_certificate'])
    if 'dual_nonnegative_cone_multipliers' in cert:
        dual=cert.pop('dual_nonnegative_cone_multipliers');ix=np.flatnonzero(dual!=0)
        cert['sparse_cone_dual']={'length':len(dual),'indices':ix,'values':dual[ix]}
    stationarity={**stationarity,'context_linear_certificate':cert}
    return {'weights':theta,'context_coordinates':x,'negative_log_score_per_read':final['objective'],'converged':passed,
        'status':'local_stationarity_and_type_rank_passed' if passed else stop,'objective_history_per_read':history,'stationarity':stationarity,
        'identification':identification,'optimizer_trials':trials,'EM_steps':em,'initial_context_repair':repair,'seconds':perf_counter()-started,
        'type_profile_minimum':final['type_profile_minimum'],'global_optimum_claim':False,'fraction_definition':'original selected-panel RNA-source shares'}


def fit_coherent_reference(model,starts,*,solver='direct',max_direct_iterations=2000,max_em_iterations=300,score_tolerance=1e-6,
                           inner_tolerance=1e-8,objective_tolerance=1e-11,max_inner_fw_steps=300):
    started=perf_counter();settings={'max_direct_iterations':max_direct_iterations,'max_em_iterations':max_em_iterations,'score_tolerance':score_tolerance,
        'inner_tolerance':inner_tolerance,'objective_tolerance':objective_tolerance,'max_inner_fw_steps':max_inner_fw_steps}
    if not starts or min(max_direct_iterations,max_em_iterations)<1 or min(score_tolerance,inner_tolerance,objective_tolerance)<=0:raise ValueError('Explicit starts and positive numerical budgets required')
    trials=[]
    for index,(theta,x) in enumerate(starts):
        before=perf_counter()
        try:fit=_one(model,theta,x,solver,settings)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':str(exc)}
        trials.append({'start':index,'fit':fit,'attempt_seconds':perf_counter()-before})
    certified=[r for r in trials if r['fit']['converged']];feasible=[r for r in trials if 'weights' in r['fit']]
    selected=min(certified or feasible,key=lambda r:r['fit']['negative_log_score_per_read']) if feasible else None
    if selected is None:return {'converged':False,'status':'all_starts_failed','attempts':trials,'seconds':perf_counter()-started}
    best=selected['fit'];return {**best,'attempts':trials,'selected_start':selected['start'],'seconds':perf_counter()-started,
        'solver':solver,'model_audit':model.audit,'target_truth_used_for_selection':False,'novel_algorithm_claim':False}
