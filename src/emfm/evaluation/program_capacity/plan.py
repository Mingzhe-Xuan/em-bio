"""Explicit capacity identities without changing the original count protocol."""
from copy import deepcopy
import hashlib
import json
import math


def canonical_sha(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def capacity_plan(base, settings, groups):
    if canonical_sha(base) != settings['base_protocol_canonical_sha256']:
        raise ValueError('Frozen complete original count protocol required')
    if type(groups) is not int or groups not in settings['program_counts']:
        raise ValueError('A fixed integer program count from the complete grid is required')
    if base.get('program_method_partitions') or base.get('program_capacity'):
        raise ValueError('Original default protocol, not a previously derived plan, required')
    result = deepcopy(base)
    learned, random = f'shared_count_M{groups}', f'shared_count_random_M{groups}'
    result.update(
        version=settings['version'] + f'-M{groups}',
        program_groups=groups,
        program_capacity={'M': groups, 'default_M': 4, 'main_method_reselected': False,
                          'base_canonical_sha256': canonical_sha(base)},
        program_method_partitions={learned: 'count', random: 'count_random'},
        new_methods=[learned, random],
        primary_method=learned,
        methods=list(base['controls']) + [learned, random],
        native_methods=['pooled_squarem', 'template_strict', learned, random],
        scope='Optional fixed-M capacity ablation; original panels/roles/targets/calibration, '
              'source starts/priors and bulk estimator unchanged. Failed points retained. '
              'Original biological parent controls remain fixed at their own original capacity.',
    )
    return result


def validate_metrics(summary, dataset, groups, settings):
    datasets = ['kang', 'baron'] if dataset == 'kang-baron' else [dataset]
    method = f'shared_count_M{groups}'
    selected = [r for r in summary['metrics'] if r['method'] == method]
    if len(selected) != len(datasets) or {r.get('dataset', dataset) for r in selected} != set(datasets):
        raise ValueError('Every planned primary dataset metric, without duplicates, required')
    answer = []
    for r in selected:
        name = r.get('dataset', dataset)
        biological = name in ('kang', 'baron')
        total = r['cases' if biological else 'folds']
        good = r['certified_cases' if biological else 'certified_folds']
        score = r['RMSE_all_cases' if biological else 'RMSE_all_folds']
        if (total != settings['expected_units'][name] or type(good) is not int
                or not 0 <= good <= total or ((good == total) != (score is not None))
                or (score is not None and (not math.isfinite(score) or score < 0))):
            raise ValueError('Original complete denominators and qualified-only scores required')
        replay = None
        if groups == 4:
            replay = good == total and score is not None and abs(
                score - settings['primary_M4_RMSE'][name]) <= settings['replay_tolerance']
            if not replay:
                raise ValueError('Main M4 score replay failed; retain outputs and inspect')
        answer.append({'dataset': name, 'M': groups, 'method': method, 'units': total,
                       'qualified_units': good, 'RMSE': score, 'M4_replay_passed': replay})
    return answer
