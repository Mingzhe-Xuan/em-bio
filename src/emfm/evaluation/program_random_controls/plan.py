"""Full grid identities, learned-score replay and complete seed denominators."""
import math
import numpy as np
from emfm.evaluation.program_capacity.plan import capacity_plan


def control_grid(settings):
    seeds=settings['additional_random_seeds']
    if (settings['program_counts']!=[1,2,4,8,16] or len(seeds)!=5 or len(set(seeds))!=5
            or any(type(s) is not int or not 0<=s<2**63 for s in seeds)):
        raise ValueError('All five fixed additional random seeds and full original M grid required')
    return [{'dataset':d,'M':m,'random_seed':s} for d in ['kang-baron','cellbench','gse220605']
            for m in settings['program_counts'] for s in seeds]


def random_control_plan(base,capacity,settings,groups,seed,*,anchor=False):
    control_grid(settings)
    if settings['program_counts']!=capacity['program_counts'] or settings['expected_units']!=capacity['expected_units']:
        raise ValueError('Original complete M grid and biological/technical units required')
    if anchor and seed is not None:raise ValueError('Original random anchor cannot override its original seed')
    if not anchor and seed not in settings['additional_random_seeds']:raise ValueError('Only the fixed five additional seeds are allowed')
    result=capacity_plan(base,capacity,groups)
    if not anchor:result['count_random_seed_override']=seed
    result['random_program_controls']={'anchor':anchor,'additional_random_seed':seed,'learned_source_model_unchanged':True,
        'query_truth_used_to_select_seed':False,'main_M_reselected':False,'seed_replicates_add_biological_units':False}
    return result


def checked_reference(reference,settings):
    keys=[(r['dataset'],r['M'],r['method']) for r in reference]
    expected={(d,m,s) for d in settings['expected_units'] for m in settings['program_counts'] for s in ['learned','random']}
    if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Complete original40 learned/random capacity points required')
    return {k:r for k,r in zip(keys,reference)}


def checked_metrics(summary,dataset,groups,seed,settings,reference,*,anchor=False):
    original=checked_reference(reference,settings);datasets=['kang','baron'] if dataset=='kang-baron' else [dataset]
    methods={f'shared_count_M{groups}':'learned',f'shared_count_random_M{groups}':'random'}
    selected=[r for r in summary['metrics'] if r['method'] in methods]
    keys=[(r.get('dataset',dataset),methods[r['method']]) for r in selected]
    if len(keys)!=len(set(keys)) or set(keys)!={(d,m) for d in datasets for m in ['learned','random']}:
        raise ValueError('Every original dataset learned/random metric, including failures, required')
    result=[]
    for r,(name,method) in zip(selected,keys):
        bio=name in ['kang','baron'];units=r['cases' if bio else 'folds'];good=r['certified_cases' if bio else 'certified_folds']
        score=r['RMSE_all_cases' if bio else 'RMSE_all_folds']
        if (units!=settings['expected_units'][name] or type(good) is not int or not 0<=good<=units
                or (good==units)!=(score is not None) or (score is not None and (not math.isfinite(score) or score<0))):
            raise ValueError('Complete original units and no successful-only RMSE required')
        expected=original[name,groups,method];replay=None
        if method=='learned' or anchor:
            old=expected['RMSE'];replay=(good==expected['qualified_units'] and ((old is None and score is None)
                or (old is not None and score is not None and abs(old-score)<=settings['replay_tolerance'])))
            if not replay:raise ValueError('Unchanged learned estimator or original-random anchor failed exact metric replay')
        result.append({'dataset':name,'M':groups,'method':method,'random_seed':seed,'anchor':anchor,
            'units':units,'qualified_units':good,'RMSE':score,'original_metric_replay_passed':replay,
            'M1_trivial_single_program':groups==1,'seed_replicates_add_biological_units':False})
    return result


def collect_points(summaries,settings,reference):
    original=checked_reference(reference,settings);grid=control_grid(settings)
    expected={(r['dataset'],r['M'],r['random_seed']) for r in grid};keys=[];points=[]
    for record in summaries:
        key=record['dataset'],record['M'],record['random_seed'];keys.append(key)
        if record['anchor'] or not record['all_learned_metrics_replayed']:raise ValueError('Only complete original-learned-replayed additional-seed producers required')
        chosen=[r for r in record['points'] if r['method']=='random']
        datasets=['kang','baron'] if record['dataset']=='kang-baron' else [record['dataset']]
        if len(chosen)!=len(datasets) or {r['dataset'] for r in chosen}!=set(datasets):raise ValueError('Complete biological or technical point set required')
        learned=[r for r in record['points'] if r['method']=='learned']
        if len(learned)!=len(datasets) or {r['dataset'] for r in learned}!=set(datasets):raise ValueError('Every unchanged learned metric replay required')
        for r in learned:
            old=original[r['dataset'],record['M'],'learned']
            if (not r['original_metric_replay_passed'] or r['qualified_units']!=old['qualified_units']
                    or ((r['RMSE'] is None)!=(old['RMSE'] is None))
                    or (r['RMSE'] is not None and abs(r['RMSE']-old['RMSE'])>settings['replay_tolerance'])):
                raise ValueError('Every learned score, including original nulls, must replay')
        for r in chosen:
            if r['M']!=record['M'] or r['random_seed']!=record['random_seed'] or r['anchor']:raise ValueError('Same fixed random-seed/M identity required')
            units=settings['expected_units'][r['dataset']];good=r['qualified_units'];score=r['RMSE']
            if (r['units']!=units or type(good) is not int or not 0<=good<=units or (good==units)!=(score is not None)
                    or (score is not None and (not math.isfinite(score) or score<0)) or r['seed_replicates_add_biological_units']):
                raise ValueError('Complete original seed failure denominator required')
        points.extend(chosen)
    if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Exactly all75 predeclared producers required; no seed selection or omission')
    keys=[(r['dataset'],r['M'],r['random_seed']) for r in points]
    wanted={(d,m,s) for d in settings['expected_units'] for m in settings['program_counts'] for s in settings['additional_random_seeds']}
    if len(keys)!=len(set(keys)) or set(keys)!=wanted:raise ValueError('Exactly all100 additional-seed points required')
    ranges=[]
    for dataset in settings['expected_units']:
        for groups in settings['program_counts']:
            rows=[r for r in points if r['dataset']==dataset and r['M']==groups];scores=[r['RMSE'] for r in rows]
            valid=all(v is not None for v in scores)
            ranges.append({'dataset':dataset,'M':groups,'expected_seeds':5,'complete_seed_scores':sum(v is not None for v in scores),
                'min_median_max_if_all_complete':[float(min(scores)),float(np.median(scores)),float(max(scores))] if valid else None,
                'original_learned_RMSE':original[dataset,groups,'learned']['RMSE'],'original_random_RMSE':original[dataset,groups,'random']['RMSE'],
                'successful_subset_range_produced':False,'population_confidence_interval':False,'M1_trivial_single_program':groups==1})
    return points,ranges
