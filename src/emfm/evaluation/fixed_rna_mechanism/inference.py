"""Inference sees allowed training sources and one query, never generator truth."""
from dataclasses import dataclass
from time import perf_counter
from subprocess import TimeoutExpired
import numpy as np
from emfm.evaluation.count_supported_programs.fitting import fit_case
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings


@dataclass(frozen=True)
class InferenceContext:
    reference: np.ndarray
    partitions: dict
    pooled_profile: np.ndarray
    source_counts: object
    source_types: np.ndarray
    source_groups: np.ndarray
    gene_ids: np.ndarray


def _valid_prediction(value, types):
    x=np.asarray(value,float)
    if (x.shape!=(types,) or not np.isfinite(x).all() or np.any(x<0)
            or abs(x.sum()-1)>1e-6):
        raise ValueError('Complete finite original-type RNA simplex required')
    return x


def infer_query(counts, context, model_plan, providers, *, seed):
    """Native batch-dependent providers receive exactly one observed query."""
    y=np.asarray(counts)
    if (y.shape!=(context.reference.shape[0],) or not np.issubdtype(y.dtype,np.integer)
            or np.any(y<0) or y.sum()<=0):
        raise ValueError('Only one positive-depth integer query is accepted')
    fits={};types=context.reference.shape[1]
    def attempt(name,function):
        before=perf_counter()
        try:
            result=function();prediction=result.get('weights')
            if prediction is not None:result['weights']=_valid_prediction(prediction,types)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,OSError,TimeoutExpired) as exc:
            result={'converged':False,'status':'query_fit_exception','error':type(exc).__name__+': '+str(exc)}
        fits[name]={'fit':result,'wall_seconds':perf_counter()-before}
    attempt('raw_free',lambda:fit_strict_free(
        TemplateGeneContext(y,context.reference,np.empty((len(y),0))),
        settings=ProgramFitSettings(**model_plan['fit_settings'])))
    raw=fits['raw_free']['fit']
    for method in ('shared_count4','shared_count_random4'):
        def call(method=method):
            if raw.get('joint_weights') is None:
                return {'converged':False,'status':'no_feasible_raw_initialization'}
            return fit_case(y,context.reference,method,context.partitions,model_plan,raw_joint=raw['joint_weights'])
        attempt(method,call)
    for method,provider in providers.items():
        def call(provider=provider):
            q,eligible,detail,seconds=provider.infer(
                y[None,:].copy(),context.pooled_profile,context.source_counts,context.source_types,seed,
                {'dataset':'kang','source_unit':'Observed training cells; whole query donor excluded',
                 'source_groups':context.source_groups,'gene_ids':context.gene_ids})
            if np.asarray(q).shape!=(1,types) or np.asarray(eligible).shape!=(1,):
                raise ValueError('Author must return exactly this single query')
            return {'weights':q[0],'converged':bool(eligible[0]),
                    'status':'author_valid_output' if eligible[0] else 'author_ineligible_output',
                    'detail':detail,'author_seconds':seconds,'queries_seen_together':1}
        attempt(method,call)
    return fits
