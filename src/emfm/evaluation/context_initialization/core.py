"""Truth-free initialization and likelihood-only selection for fixed models."""
import numpy as np
from emfm.models.rna_sampling_context.fit import _stationarity


def positive_simplex(value,floor):
    value=np.asarray(value,float)
    if value.ndim!=1 or not len(value) or not np.isfinite(value).all() or np.any(value<0) or value.sum()<=0 or not np.isfinite(value.sum()) or not 0<floor<1/len(value):
        raise ValueError('Nonnegative finite seed vector and bounded positive floor required')
    result=np.maximum(value/value.sum(),floor)
    return result/result.sum()


def best_likelihood(records):
    eligible=[r for r in records if r.get('negative_log_score_per_read') is not None
              and np.isfinite(r['negative_log_score_per_read']) and r.get('weights') is not None]
    if not eligible:return None
    return min(eligible,key=lambda r:(r['negative_log_score_per_read'],r.get('kind')!='fit',r['candidate_id']))


def _parent(records,method):
    values=[{**r,'candidate_id':r['fit_id'],'kind':'fit'} for r in records if r['method']==method]
    return best_likelihood(values)


def build_starts(yields,parent_fits,single_fits,*,floor,single_other_mass):
    yields=np.asarray(yields,float)
    if yields.ndim!=2 or min(yields.shape)<1 or not np.isfinite(yields).all() or np.any(yields<=0):raise ValueError('Positive type/template yields required')
    types,templates=yields.shape
    if not 0<single_other_mass<1/templates:raise ValueError('Interior single-template mass required')
    starts=[{'name':'uniform','weights':np.full(types,1/types),'context':np.full(templates,1/templates),'source_fit_id':None}]
    old=_parent(parent_fits,'normalized_shared_old')
    free=_parent(parent_fits,'independent_flat')
    if old is None or free is None:raise ValueError('Feasible frozen shared/free parent seeds required')
    weights=np.asarray(old['weights'],float);context=np.asarray(old['context_weights'],float)
    if weights.shape!=(types,) or context.shape!=(1,templates):raise ValueError('Aligned parent shared seed required')
    starts.append({'name':'old_shared','weights':positive_simplex(weights,floor),'context':positive_simplex(context[0],floor),'source_fit_id':old['fit_id']})
    joint=np.asarray(free['joint_weights'],float)
    if joint.shape!=yields.shape or not np.isfinite(joint).all() or np.any(joint<0) or joint.sum()<=0:raise ValueError('Aligned free joint seed required')
    cells=joint/yields;cell_margin=positive_simplex(cells.sum(axis=1),floor);rho=positive_simplex(cells.sum(axis=0),floor)
    theta=positive_simplex(cell_margin*(yields@rho),floor)
    starts.append({'name':'free_cell_projection','weights':theta,'context':rho,'source_fit_id':free['fit_id']})
    single=best_likelihood([{**r,'candidate_id':r['fit_id'],'kind':'fit'} for r in single_fits])
    if single is None:raise ValueError('At least one feasible single-template seed required')
    if np.asarray(single['weights']).shape!=(types,) or not 0<=single['template_index']<templates:raise ValueError('Aligned single-template seed required')
    rho=np.full(templates,single_other_mass);rho[single['template_index']]=1-single_other_mass*(templates-1)
    starts.append({'name':'best_single_template','weights':positive_simplex(single['weights'],floor),'context':rho,'source_fit_id':single['fit_id']})
    return starts


def initial_candidate(prepared,start,settings):
    theta,rho=start['weights'],start['context'];beta=np.log(rho[:-1])-np.log(rho[-1])
    answer=prepared.evaluate(theta,beta)
    return {'weights':theta,'context_coordinates':rho,'conditional_calibrated_cell_fractions':answer['conditional_calibrated_cell_fractions'],
            'negative_log_score_per_read':answer['objective'],'observed_stationarity_gap':_stationarity(answer,theta),
            'initial_stationarity_passes':_stationarity(answer,theta)<=settings.score_tolerance,
            'converged':False,'status':'unoptimized_initial_point','kind':'initial','seconds':0.}
