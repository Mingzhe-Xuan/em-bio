"""Unbounded family simulator, observed-only enrolled readers and scoring."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.lineage_family_likelihood import FamilyModelSettings,FamilyFitSettings,PreparedFamily,fit_family,predictive_log_probabilities,predictive_from_parameters
from emfm.models.lineage_family_likelihood.negative_binomial import NBSettings,fit_negative_binomial,features,log_probabilities


class SimulationResourceLimit(RuntimeError):pass


def simulate_role(n,design_ids,law,case,settings,rng,maximum):
    if type(n) is not int or n<1:raise ValueError('Positive fixed source clone count required')
    counts=np.asarray(law['counts'],int);probabilities=np.asarray(law['probabilities'],float)
    if counts.ndim!=1 or probabilities.shape!=counts.shape or np.any(counts<1) or np.any(probabilities<0) or not np.isclose(probabilities.sum(),1.,rtol=0,atol=1e-12):raise ValueError('Initial law required')
    N=rng.choice(counts,size=n,p=probabilities);D=rng.choice(design_ids,size=n)
    removed=rng.binomial(N,settings.early_harvest)
    X=rng.binomial(removed,np.asarray(settings.early_capture_by_design)[D]);remaining=N-removed
    K=rng.binomial(remaining,case['v']);Y=np.zeros(n,dtype=np.int64);positive=K>0
    Y[positive]=K[positive]+rng.negative_binomial(K[positive],1-case['r'])
    if np.any(Y<0) or np.any(Y>maximum):raise SimulationResourceLimit('Generated offspring exceeds resource bound; no truncation/resampling')
    return {'observed_early':X,'observed_late':Y,'design':D,'actual_initial':N,
            'removed':removed,'remaining':remaining,'active_families':K}


def simulate_dataset(plan,law,case,n,seed):
    settings=FamilyModelSettings(**plan['model_settings']).validate();generation=plan['generation']
    rng=np.random.default_rng(seed);arrays={}
    for role,size,design_ids in [('train',n,generation['train_design_ids']),('test',generation['source_test_clone_count'],generation['test_design_ids'])]:
        arrays.update({role+'_'+key:value for key,value in simulate_role(size,design_ids,law,case,settings,rng,generation['maximum_generated_count']).items()})
    return arrays


def load_enrolled(path,role,minimum):
    if role not in ('train','test'):raise ValueError('Explicit role required')
    with np.load(path,allow_pickle=False) as data:
        X,Y,D=[np.asarray(data[role+'_'+key]).copy() for key in ('observed_early','observed_late','design')]
    if X.ndim!=1 or X.shape!=Y.shape or X.shape!=D.shape or any(not np.isfinite(a).all() or np.any(a<0) or np.any(a!=np.floor(a)) for a in (X,Y,D)):
        raise ValueError('Aligned observed integer count/design vectors required')
    keep=X>=minimum
    return X[keep],Y[keep],D[keep],{'source_clones':len(X),'enrolled_clones':int(keep.sum()),'late_zero_enrolled':int(np.count_nonzero(Y[keep]==0))}


def score_family(test,theta):
    values=predictive_log_probabilities(test,theta)
    return float(-test.multiplicity@values/test.samples)


def fit_one(train,test,method,plan):
    model=FamilyModelSettings(**plan['model_settings']).validate();settings=FamilyFitSettings(**plan['fit_settings']).validate()
    X,Y,D=train;test_X,test_Y,test_D=test;started=perf_counter()
    if method=='conditional-NB':
        nb=NBSettings(**plan['nb_settings']).validate();answer=fit_negative_binomial(X,Y,D,model,settings=nb)
        A,B,TY=features(test_X,test_Y,test_D,model)
        def score(theta):return float(-log_probabilities(np.asarray(theta),A,B,TY,nb)[0].mean())
    else:
        if method=='ignore-enrollment-EM':model=replace(model,selection_model='ignore_enrollment_negative_control')
        elif method not in ('family-EM','family-direct'):raise ValueError('Unknown fixed method')
        prepared=PreparedFamily(X,Y,D,settings=model);testing=PreparedFamily(test_X,test_Y,test_D,settings=model)
        answer=fit_family(prepared,optimizer='direct' if method=='family-direct' else 'em',settings=settings)
        def score(theta):return score_family(testing,theta)
    seconds=perf_counter()-started
    valid=answer.get('theta') is not None
    candidate=answer.get('best_candidate',{}).get('theta')
    return answer,{'method':method,'status':answer['status'],'fit_seconds':seconds,
        'test_nll':score(answer['theta']) if valid else None,
        'candidate_test_nll':score(candidate) if candidate is not None else None,
        'selection_training_scope_valid':method!='ignore-enrollment-EM'}


def oracle_score(test,law,case,plan):
    model=FamilyModelSettings(**plan['model_settings']).validate();prepared=PreparedFamily(*test,settings=model)
    probabilities={n:p for n,p in zip(law['counts'],law['probabilities'])}
    pi=[probabilities.get(n,0.) for n in model.initial_counts]
    values=predictive_from_parameters(prepared,case['v'],case['r'],pi)
    return float(-prepared.multiplicity@values/prepared.samples)
