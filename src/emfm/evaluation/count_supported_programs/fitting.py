"""Count-supported partitions, leaving the bulk estimator unchanged."""
import hashlib
import numpy as np
from emfm.models.count_supported_programs import ConditionalPrograms, fit_programs
from emfm.models.program_profile import matched_random_partition
from emfm.evaluation.programwise_rna.fitting import prepare_programs, fit_program_case as old_fit_case


def identity_seed(plan, identity):
    return int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity).encode()).digest()[:8], 'big')


def matched_count_random_seed(plan,identity):
    override=plan.get('count_random_seed_override')
    if override is not None and (type(override) is not int or not 0<=override<2**63):
        raise ValueError('Optional random-partition seed must be an explicit nonnegative integer')
    return identity_seed(plan if override is None else {'seed':override},identity+'|count-random')


def prepare_count_programs(reference, source_counts, plan, identity, *, common_reference=None,
                           allow_fractional_counts=False, evidence_weights=None):
    widths = [x.shape[1] for x in source_counts]
    parts, audit = prepare_programs(reference, plan, identity, common_reference=common_reference,
                                    actual_template_counts=widths)
    try:
        model = ConditionalPrograms(source_counts, plan['program_groups'],
                                    allow_fractional_counts=allow_fractional_counts,
                                    evidence_weights=evidence_weights, **plan['count_program_prior'],
                                    **plan.get('count_program_model',{}))
        starts = [(name, parts[name]) for name in ('type','common') if name in parts]
        starts.append(('balanced_random', np.random.default_rng(identity_seed(plan, identity)).permutation(np.arange(model.genes)%model.groups)))
        fit = fit_programs(model, starts, **plan['count_program_fit'])
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        fit = {'converged':False,'status':'source_program_exception','labels':None,'error':type(exc).__name__+': '+str(exc)}
    if fit['converged']:
        parts['count'] = np.asarray(fit['labels'])
        parts['count_random'] = matched_random_partition(parts['count'], seed=matched_count_random_seed(plan,identity))
    audit['count'] = {k:v for k,v in fit.items() if k not in ['profiles','responsibilities','labels']}
    audit['count']['profile_prior'] = plan['count_program_prior']
    audit['count']['evidence_weights_supplied'] = evidence_weights is not None
    audit['count']['source_model_options'] = plan.get('count_program_model',{})
    audit['count']['program_sizes'] = np.bincount(fit['labels']) if fit['labels'] is not None else None
    return parts, audit, fit


def fitted_partition_model(counts, labels, plan):
    labels = np.asarray(labels); groups = len(np.unique(labels))
    model = ConditionalPrograms(counts, groups, **plan['count_program_prior'])
    responsibility = np.eye(groups)[labels]
    profiles, weights = model.m_step(responsibility)
    return {'profiles':profiles, 'weights':weights, 'responsibilities':responsibility, 'labels':labels}, model.exposures


def fit_case(counts, reference, method, parts, plan, *, raw_joint, allow_fractional_counts=False,
             safe_trial_evaluation=False):
    aliases = plan.get('program_method_partitions', {})
    legacy = {'shared_count_random4': 'count_random', 'shared_count4': 'count',
              'shared_common4': 'common', 'shared_type4': 'type'}
    if set(aliases) & set(legacy) or any(v not in {'count', 'count_random', 'common', 'type'} for v in aliases.values()):
        raise ValueError('Optional program aliases must preserve legacy names and use known partitions')
    key = aliases.get(method, legacy.get(method, 'type'))
    if key not in parts:
        return {'converged':False, 'status':'source_partition_ineligible', 'program_partition':key}
    fit = old_fit_case(counts, reference, 'shared_type4', {'type':parts[key]}, plan,
                       raw_joint=raw_joint, allow_fractional_counts=allow_fractional_counts,
                       safe_trial_evaluation=safe_trial_evaluation)
    return {**fit, 'program_partition':key, 'bulk_estimator_unchanged':True,
            'source_count_programs_used':key in ('count','count_random')}


def save_fit_arrays(arrays, name, reference, parts, fit):
    arrays[name+'_reference'] = reference
    for key,g in parts.items(): arrays[name+'_'+key] = g
    if 'responsibilities' in fit:arrays[name+'_gene_responsibilities'] = fit['responsibilities']
    if 'weights' in fit:arrays[name+'_program_weights'] = fit['weights']
    for k,p in enumerate(fit.get('profiles',[])): arrays[name+'_source_program_type'+str(k)] = p
