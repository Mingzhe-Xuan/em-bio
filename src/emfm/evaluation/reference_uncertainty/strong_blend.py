"""Original finite-reference deletions with two additional native BLEND fits."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from emfm.evaluation.donor_bootstrap.inputs import bootstrap_reference
from emfm.evaluation.donor_bootstrap.design import canonical_partition
from emfm.evaluation.donor_bootstrap.study import case_grid, score_cases
from emfm.evaluation.donor_bootstrap.fitting import ERRORS
from emfm.evaluation.paired_analysis.study import write_json, write_rows
from .study import drop_donor, complete_range
from .collection import fixed_query_reference_omissions

COMPARATORS = ('blend-default-full-rna', 'blend-emmap-full-rna')
PRIMARY = 'shared_count4'


def reference_inputs(context, donors, minimum=2):
    reference, source, pooled, identity = bootstrap_reference(context, donors,
        {d: 1 for d in donors}, minimum_training_donors=minimum)
    counts = sparse.vstack([sparse.csr_matrix(x.T) for x in source], format='csr')
    types = np.repeat(np.arange(len(context.types)), len(context.source_donors))
    groups = np.tile(np.asarray(context.source_donors), len(context.types))
    hashes = dict(reference_sha256=hashlib.sha256(np.asarray(reference, dtype='<f8').tobytes()).hexdigest(),
        pooled_signature_sha256=hashlib.sha256(np.asarray(pooled, dtype='<f8').tobytes()).hexdigest())
    return pooled, counts, types, groups, hashes, identity


def primary_traces(directory, cases, donors):
    expected = {(None, c['inference'].case_id) for c in cases}
    expected |= {(d, c['inference'].case_id) for d in donors for c in cases if c['inference'].query_donor != d}
    cache = {}
    with gzip.open(Path(directory) / 'query-refit-traces.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['kind'] == 'all_ones_refit':
                omitted = None
            elif row['kind'] == 'whole_cohort_delete_one_refit':
                omitted = row['omitted']
                if (set(row['remaining_donors']) != set(donors) - {omitted}
                        or len(row['remaining_donors']) != len(donors) - 1):
                    raise ValueError('Exact original remaining donor identities required')
            else:
                raise ValueError('Only the original complete anchor and deletion traces are accepted')
            key = omitted, row['case_id']
            if key in cache:
                raise ValueError('No duplicate primary refit context allowed')
            record = row['fit']
            if (record.get('query_truth_seen_by_inference') is not False
                    or record.get('fixed_original_panel') is not True
                    or record.get('main_method_or_budget_changed') is not False
                    or set(record['methods']) != {PRIMARY, 'emixed-rna'}):
                raise ValueError('Original query-blind unchanged primary refits required')
            cache[key] = record
    if set(cache) != expected:
        raise ValueError('Every exact original primary anchor and deletion refit is required')
    return cache


def refit_context(context, donors, omitted, cached, providers, *, seed, minimum=2):
    pooled, counts, types, groups, hashes, identity = reference_inputs(context, donors, minimum)
    if (any(cached.get(k) != value for k, value in hashes.items())
            or cached['source_identity_audit'] != identity):
        raise ValueError('Cached primary must match this exact raw reference and pooled signature')
    methods = {PRIMARY: dict(cached['methods'][PRIMARY])}
    native = {}
    for method, provider in providers.items():
        before = perf_counter()
        try:
            actual_seed = int.from_bytes(hashlib.sha256(
                (str(seed) + '|' + context.dataset + '|' + context.case_id).encode()).digest()[:4], 'big')
            prediction, eligible, detail, seconds = provider.infer(context.observed[None, :].copy(),
                pooled.copy(), counts.copy(), types.copy(), actual_seed,
                dict(dataset=context.dataset, source_unit='Actual donor/type aggregates; entire query identity excluded',
                     source_groups=groups.copy()))
            q, valid = np.asarray(prediction, float), np.asarray(eligible)
            if (q.shape != (1, len(context.types)) or valid.shape != (1,)
                    or not np.isfinite(q).all() or np.any(q < 0)
                    or not np.allclose(q.sum(1), 1, atol=1e-6, rtol=0)):
                raise ValueError('One complete original-type native prediction required')
            methods[method] = dict(prediction=q[0].tolist(), qualified=bool(valid[0]),
                status='author_valid_output' if valid[0] else 'author_ineligible_output', error=None)
            native[method] = dict(detail=detail, seconds=seconds, seed=actual_seed)
        except ERRORS as exc:
            methods[method] = dict(prediction=None, qualified=False,
                status='strong_reference_author_exception', error=type(exc).__name__ + ': ' + str(exc))
            native[method] = dict(wall_seconds=perf_counter()-before)
    return dict(methods=methods, **hashes, source_identity_audit=identity, native=native,
                omitted=omitted, reused_exact_completed_primary=True, query_truth_seen_by_inference=False)


def run(cases, base, settings, dataset, output, cache, providers, anchors):
    output = Path(output)
    rule = base['datasets'][dataset]
    donors = tuple(rule['donors'])
    case_grid(cases, rule)
    if tuple(providers) != COMPARATORS or tuple(settings['comparators']) != COMPARATORS:
        raise ValueError('Both predeclared BLEND settings are required in fixed order')
    expected_cache = {(None, c['inference'].case_id) for c in cases}
    expected_cache |= {(d, c['inference'].case_id) for d in donors for c in cases if c['inference'].query_donor != d}
    if set(cache) != expected_cache:
        raise ValueError('Every exact original primary refit context is required before native fitting')
    methods = [PRIMARY, *COMPARATORS]
    tolerance = settings['replay_tolerance']
    all_rows, anchor_records, drift, replay = [], {}, [], []
    def fit(context, ids, omitted):
        return refit_context(context, ids, omitted, cache[(omitted, context.case_id)], providers,
            seed=settings['provider_seed'], minimum=base['minimum_training_donors'])
    with gzip.open(output / 'native-refit-traces.jsonl.gz', 'xt', encoding='utf-8') as traces:
        def save(record, case_id):
            traces.write(json.dumps(dict(case_id=case_id, fit=record), allow_nan=False)+'\n')
            traces.flush()
        for case in cases:
            context = case['inference']
            record = fit(context, donors, None)
            anchor_records[context.case_id] = record
            save(record, context.case_id)
            old = cache[(None, context.case_id)]
            same_partition = canonical_partition(old['count_labels']) == canonical_partition(case['original_labels'])
            errors = {}
            for method in methods:
                target = case['original_predictions'][PRIMARY] if method == PRIMARY else anchors[method][context.case_id]
                value = record['methods'][method]
                errors[method] = (float(np.max(np.abs(np.asarray(value['prediction'])-target)))
                                  if value['qualified'] else None)
            replay.append(dict(case_id=context.case_id, hard_partition_replayed=same_partition,
                prediction_max_absolute_errors=errors,
                qualified=same_partition and all(v is not None and v <= tolerance for v in errors.values())))
        anchor_score, anchor_rows = score_cases(cases, anchor_records, donors, {d: 1 for d in donors}, methods)
        write_json(output / 'anchor-replay.json', dict(cases=replay, **anchor_score))
        if not anchor_score['complete'] or not all(r['qualified'] for r in replay):
            raise ValueError('Every original primary and both native BLEND anchors must replay before deletion fits')
        for omitted in donors:
            reduced, remaining = drop_donor(cases, donors, omitted, base['minimum_training_donors'])
            records = {}
            for case in reduced:
                context = case['inference']
                record = fit(context, remaining, omitted)
                records[context.case_id] = record
                save(record, context.case_id)
                for method in methods:
                    value = record['methods'][method]
                    drift.append(dict(omitted=omitted, case_id=context.case_id, donor=context.query_donor,
                        condition=context.condition, method=method, qualified=value['qualified'],
                        prediction_L1_change=float(np.abs(np.asarray(value['prediction'])-
                            anchor_records[context.case_id]['methods'][method]['prediction']).sum()) if value['qualified'] else None))
            score, rows = score_cases(reduced, records, remaining, {d: 1 for d in remaining}, methods)
            all_rows.extend(dict(omitted=omitted, **row) for row in rows)
            write_json(output / 'progress.json', dict(completed_deletions=len({r['omitted'] for r in all_rows}),
                                                     planned_deletions=len(donors)))
    fixed, cohort, comparisons = {}, {}, []
    for comparator in COMPARATORS:
        pair = [PRIMARY, comparator]
        pair_anchors = [r for r in anchor_rows if r['method'] in pair]
        pair_deletions = [r for r in all_rows if r['method'] in pair]
        fixed[comparator] = fixed_query_reference_omissions(pair_anchors, pair_deletions, donors, pair)
        cohort[comparator] = []
        for omitted in donors:
            rows = [r for r in pair_deletions if r['omitted'] == omitted]
            values = {m: [r['MSE'] for r in rows if r['method'] == m] for m in pair}
            scores = {m: float(np.mean(v)) if len(v) == (len(donors)-1)*rule['conditions_per_donor']
                      and all(x is not None for x in v) else None for m, v in values.items()}
            valid = all(v is not None for v in scores.values())
            cohort[comparator].append(dict(omitted=omitted, complete=valid, method_MSE=scores,
                delta_MSE=scores[PRIMARY]-scores[comparator] if valid else None,
                delta_RMSE=float(np.sqrt(scores[PRIMARY])-np.sqrt(scores[comparator])) if valid else None))
        for estimand, rows in [('fixed_original_queries', fixed[comparator]), ('whole_cohort_deletion', cohort[comparator])]:
            comparisons.append(dict(comparator=comparator, estimand=estimand, planned_deletions=len(donors),
                complete_deletions=sum(r['complete'] for r in rows),
                delta_MSE_range=complete_range([r['delta_MSE'] for r in rows], len(donors)),
                delta_RMSE_range=complete_range([r['delta_RMSE'] for r in rows], len(donors))))
    write_rows(output / 'anchor-query-scores.tsv', anchor_rows)
    write_rows(output / 'query-scores.tsv', all_rows)
    write_rows(output / 'prediction-drift.tsv', drift)
    write_json(output / 'fixed-query-reference-effects.json', fixed)
    write_json(output / 'whole-cohort-deletion-effects.json', cohort)
    summary = dict(dataset=dataset, original_donors=list(donors), methods=methods,
        original_RMSE=anchor_score['RMSE'], comparisons=comparisons,
        exact_completed_primary_contexts_reused=len(cases)+len(donors)*(len(donors)-1)*rule['conditions_per_donor'],
        new_native_author_calls=2*(len(cases)+len(donors)*(len(donors)-1)*rule['conditions_per_donor']),
        population_confidence_interval=False, independent_deletion_replicates_claimed=False,
        successful_subset_ranges_produced=False, primary_refits_repeated=False)
    write_json(output / 'summary.json', summary)
    return summary
