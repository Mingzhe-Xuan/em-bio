"""Source-only program preparation and matched statistical estimators."""
import hashlib
import numpy as np
from emfm.models.programwise_rna import ProgramwiseRNA,fit_programwise,response_partition
from emfm.models.program_profile import ProgramProfile,fit_program_profile,matched_random_partition
from emfm.models.shared_program_deconvolution import ProgramFitSettings


def compact_fit(fit):
    if 'probability' not in fit:return fit
    return {**{k:v for k,v in fit.items() if k!='probability'},
        'probability_reconstruction':'saved program/reference axes, conditional_component_weights and each observed_fraction; no probability clipping'}


def prepare_programs(reference,plan,identity,*,common_reference=None,actual_template_counts=None):
    seed=int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity).encode()).digest()[:8],'big')
    parts={};audits={}
    for name,mode in [('common','common'),('type','type_specific')]:
        try:
            r=reference if name=='type' or common_reference is None else common_reference
            options={'actual_template_counts':actual_template_counts} if name=='type' else {}
            parts[name],audits[name]=response_partition(r,plan['program_groups'],mode=mode,**options)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:audits[name]={'eligible':False,'error':str(exc)}
    if 'type' in parts:
        parts['random']=matched_random_partition(parts['type'],seed=seed)
        audits['random']={'sizes':np.bincount(parts['random']),'source_only':True,'size_matched_to':'type'}
    return parts,audits


def fit_program_case(counts,reference,method,parts,plan,*,raw_joint=None,allow_fractional_counts=False,
                     safe_trial_evaluation=False):
    key='common' if 'common' in method else 'random' if 'random' in method else 'type'
    if key not in parts:return {'converged':False,'status':'source_partition_failed','partition':key}
    settings=ProgramFitSettings(**plan['fit_settings'])
    if method.startswith('shared_'):
        if raw_joint is None:raise ValueError('Paid strict raw seed required for matched shared-amplitude control')
        start=np.maximum(np.asarray(raw_joint).reshape(-1),plan['seed_floor']);start/=start.sum()
        starts=[np.full(len(start),1/len(start)),start,np.random.default_rng(plan['seed']).dirichlet(np.ones(len(start)))]
        fit=fit_program_profile(ProgramProfile(counts,reference,parts[key],allow_fractional_counts=allow_fractional_counts),starts,max_iterations=settings.max_iterations,score_tolerance=settings.score_tolerance,safe_trial_evaluation=safe_trial_evaluation)
    else:
        solver='squarem' if method.endswith('squarem') else 'em' if method.endswith('_em') else 'direct'
        fit=fit_programwise(ProgramwiseRNA(counts,reference,parts[key],allow_fractional_counts=allow_fractional_counts),solver=solver,settings=settings,**plan['program_em_settings'])
    return {**fit,'program_partition':key,'program_count':plan['program_groups'],'query_truth_used_for_selection':False}
