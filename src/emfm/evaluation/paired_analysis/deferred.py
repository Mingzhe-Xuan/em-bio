"""Freeze complete later-ready producers for the original paired analysis."""
from copy import deepcopy
import re
from emfm.evaluation.efficiency.additional import METHODS, COUNTS, validate_baseline

BASE_PARENTS = ('main-biology', 'main-cellbench', 'main-gse220605', 'input-bundle')


def settings_for_completed(base, plan, completed, index):
    if (base['expected_folds'] != COUNTS or base['primary_method'] != 'shared_count4'
            or base['sensitivity_repeats'] != 2000 or base['replay_tolerance'] != 1e-7
            or set(plan['baselines']) != set(METHODS) or set(completed) != set(METHODS)):
        raise ValueError('Both declared baselines and the unchanged original paired protocol required')
    settings = deepcopy(base)
    settings['version'] = plan['version']
    settings['comparators'] = list(METHODS)
    settings['parents'] = {name: deepcopy(base['parents'][name]) for name in BASE_PARENTS}
    settings['replay_RMSE'] = {'shared_count4': deepcopy(base['replay_RMSE']['shared_count4'])}
    audits = {}
    for method in METHODS:
        declared, data = plan['baselines'][method], completed[method]
        spec, done = data['spec'], data['done']
        if (any(spec.get(k) != declared[k] for k in ('job_id', 'source'))
                or any(not isinstance(r.get('qualified'), bool) for r in data['folds'])
                or not re.fullmatch(r'[0-9a-f]{64}', done.get('protocol_sha256', ''))
                or any(not re.fullmatch(r'[0-9a-f]{64}', spec.get(k, ''))
                       for k in ('manifest_sha256', 'status_sha256'))):
            raise ValueError('Exact predeclared producer, Boolean fit status and full artifact pins required')
        audits[method] = validate_baseline(method, declared, done, data['folds'], data['summary'],
                                           index, base['parents']['input-bundle'])
        settings['parents'][method] = {
            'method': method, 'category': 'external-baseline-runs',
            **{k: spec[k] for k in ('job_id', 'source', 'manifest_sha256', 'status_sha256')},
            'protocol_sha256': done['protocol_sha256']}
        settings['replay_RMSE'][method] = {r['dataset']: r['RMSE'] for r in data['summary']['metrics']}
    settings['scope'] = ('Optional fixed-prediction cluster-weight sensitivity for both predeclared '
                         'complete original34-fold producers; no refits or population confidence intervals. '
                         'All original failed folds and null macro scores retained.')
    return settings, audits
