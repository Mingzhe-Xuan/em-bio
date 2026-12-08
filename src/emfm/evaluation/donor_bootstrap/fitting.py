"""The unchanged primary estimator and native EMixed refit empirical donors."""
from subprocess import TimeoutExpired
from time import perf_counter
import hashlib
import numpy as np
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.evaluation.count_supported_programs.fitting import prepare_count_programs,fit_case
from emfm.models.author_emixed import author_emixed_rna
from .inputs import bootstrap_reference

ERRORS=(ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,OSError,TimeoutExpired)


def prediction_record(value,k):
    q=value.get('weights');qualified=bool(value.get('converged',False) and q is not None)
    if q is not None:
        q=np.asarray(q,float)
        if q.shape!=(k,) or not np.isfinite(q).all() or np.any(q<0) or abs(q.sum()-1)>1e-6:
            raise ValueError('Complete original-type RNA simplex required')
        q=q.tolist()
    return {'prediction':q,'qualified':qualified,'status':value.get('status','unspecified'),'error':value.get('error')}


def refit(case,donors,multiplicity,model_plan,*,minimum_training_donors,archive_cache,rscript,author_manifest):
    began=perf_counter();reference,source,pooled,identity=bootstrap_reference(case,donors,multiplicity,minimum_training_donors=minimum_training_donors)
    before=perf_counter()
    try:parts,program_audit,program_fit=prepare_count_programs(reference,source,model_plan,case.dataset+'|'+case.case_id)
    except ERRORS as exc:
        parts={};program_fit={'converged':False}
        program_audit={'status':'bootstrap_source_program_exception','error':type(exc).__name__+': '+str(exc)}
    source_seconds=perf_counter()-before
    try:
        raw=fit_strict_free(TemplateGeneContext(case.observed,reference,np.empty((len(case.observed),0))),settings=ProgramFitSettings(**model_plan['fit_settings']))
    except ERRORS as exc:raw={'converged':False,'status':'bootstrap_raw_initialization_exception','error':type(exc).__name__+': '+str(exc)}
    try:
        primary=fit_case(case.observed,reference,'shared_count4',parts,model_plan,raw_joint=raw['joint_weights']) if raw.get('joint_weights') is not None else {
            'converged':False,'status':'no_feasible_raw_initialization'}
        primary_record=prediction_record(primary,len(case.types))
    except ERRORS as exc:
        primary={'converged':False,'status':'bootstrap_primary_fit_exception','error':type(exc).__name__+': '+str(exc)}
        primary_record=prediction_record(primary,len(case.types))
    try:
        external=author_emixed_rna(case.observed[None,:],pooled,archive_cache,rscript,manifest_path=author_manifest)
        external_record=prediction_record({'weights':external['native_read_fractions'][0],'converged':True,'status':'author_valid_output'},len(case.types))
        author={key:external[key] for key in ['source','native_iterations_limit','native_stopping_frobenius','seconds_including_process']}
    except ERRORS as exc:
        external_record=prediction_record({'converged':False,'status':'bootstrap_author_fit_exception','error':type(exc).__name__+': '+str(exc)},len(case.types));author={}
    return {'methods':{'shared_count4':primary_record,'emixed-rna':external_record},
        'count_labels':parts.get('count'),'source_program_audit':program_audit,'source_program_qualified':bool(program_fit['converged']),
        'reference_sha256':hashlib.sha256(np.asarray(reference,dtype='<f8').tobytes()).hexdigest(),
        'pooled_signature_sha256':hashlib.sha256(np.asarray(pooled,dtype='<f8').tobytes()).hexdigest(),
        'source_identity_audit':identity,'source_seconds':source_seconds,'seconds':perf_counter()-began,
        'primary_fit':primary,'raw_initialization':raw,'author_details':author,
        'query_truth_seen_by_inference':False,'fixed_original_panel':True,'main_method_or_budget_changed':False}
