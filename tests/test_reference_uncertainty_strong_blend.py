import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy import sparse
from test_reference_uncertainty import fixture
from emfm.evaluation.reference_uncertainty.study import drop_donor
from emfm.evaluation.external_baselines.advanced import grouped_reference
from emfm.evaluation.reference_uncertainty.strong_blend import (
    PRIMARY, COMPARATORS, reference_inputs, primary_traces, run)


def complete_fixture():
    cases, base, donors = fixture()
    cache = {}
    designs = [(None, cases, donors)] + [(d, *drop_donor(cases, donors, d)) for d in donors]
    for omitted, selected, identities in designs:
        for row in selected:
            c = row['inference']
            *_, hashes, identity = reference_inputs(c, identities)
            cache[omitted, c.case_id] = dict(**hashes, source_identity_audit=identity,
                count_labels=(np.arange(8) % 2).tolist(), query_truth_seen_by_inference=False,
                fixed_original_panel=True, main_method_or_budget_changed=False,
                methods={PRIMARY: dict(prediction=[.3, .7] if omitted is None else [.31, .69],
                                       qualified=True, status='valid', error=None),
                         'emixed-rna': dict(prediction=[.4, .6], qualified=True, status='valid', error=None)})
    settings = dict(comparators=list(COMPARATORS), provider_seed=20261208, replay_tolerance=1e-7)
    anchors = {m: {c['inference'].case_id: np.array([.4+i*.1, .6-i*.1]) for c in cases}
               for i, m in enumerate(COMPARATORS)}
    return cases, base, settings, donors, cache, anchors


class RecordingProvider:
    def __init__(self, index, *, fail=False, mismatch=False):
        self.index, self.fail, self.mismatch = index, fail, mismatch
        self.calls = []

    def infer(self, query, pooled, counts, types, seed, metadata):
        self.calls.append(dict(query=query.copy(), pooled=pooled.copy(), counts=counts.copy(),
                               types=types.copy(), seed=seed, metadata=copy.deepcopy(metadata)))
        if self.fail and len(set(metadata['source_groups'])) == 2:
            raise RuntimeError('synthetic native failure')
        p = .4+self.index*.1+(0.1 if self.mismatch else 0)
        return np.array([[p, 1-p]]), np.array([True]), dict(original_native=True), .01


class StrongReferenceUncertaintyTests(unittest.TestCase):
    def execute(self, *, fail=False, mismatch=False, mutate=None, cache_change=None):
        cases, base, settings, donors, cache, anchors = complete_fixture()
        if mutate: cases = mutate(cases)
        if cache_change: cache_change(cache)
        providers = {m: RecordingProvider(i, fail=fail and i == 0, mismatch=mismatch and i == 0)
                     for i, m in enumerate(COMPARATORS)}
        with tempfile.TemporaryDirectory() as directory:
            result = run(cases, base, settings, 'kang', directory, cache, providers, anchors)
            outputs = {p.name: json.loads(p.read_text()) for p in Path(directory).glob('*.json')}
        return result, outputs, providers

    def test_full_tiny_grid_both_estimands_all_contexts_and_no_primary_refits(self):
        result, outputs, providers = self.execute()
        self.assertEqual(result['new_native_author_calls'], 64)
        self.assertEqual(result['exact_completed_primary_contexts_reused'], 32)
        self.assertFalse(result['primary_refits_repeated'])
        self.assertFalse(result['population_confidence_interval'])
        self.assertFalse(result['successful_subset_ranges_produced'])
        self.assertEqual(len(result['comparisons']), 4)
        self.assertTrue(all(row['complete_deletions'] == 4 for row in result['comparisons']))
        self.assertEqual(set(outputs['fixed-query-reference-effects.json']), set(COMPARATORS))
        self.assertTrue(all(len(p.calls) == 32 for p in providers.values()))

    def test_real_donor_type_sums_equal_unchanged_native_grouped_reference(self):
        cases, _, _, donors, _, _ = complete_fixture()
        context = cases[0]['inference']
        pooled, prepared, types, groups, _, identity = reference_inputs(context, donors)
        raw, raw_types, raw_groups = [], [], []
        for k, x in enumerate(context.source_by_type):
            for i, donor in enumerate(context.source_donors):
                half = np.floor(x[:, i]/2)
                raw.extend([half, x[:, i]-half])
                raw_types.extend([k, k]); raw_groups.extend([donor, donor])
        expected, expected_types = grouped_reference(sparse.csr_matrix(np.asarray(raw)),
            np.array(raw_types), np.array(raw_groups), len(context.types))
        actual, actual_types = grouped_reference(prepared, types, groups, len(context.types))
        np.testing.assert_array_equal(actual.toarray(), expected.toarray())
        np.testing.assert_array_equal(actual_types, expected_types)
        self.assertNotIn(context.query_donor, identity['source_column_original_identities'])
        np.testing.assert_allclose(pooled.sum(0), 1)

    def test_single_query_seed_whole_identity_exclusion_and_truth_blindness(self):
        result, _, providers = self.execute()
        cases, _, _, donors, _, _ = complete_fixture()
        for method, provider in providers.items():
            for call, case in zip(provider.calls, cases):
                context = case['inference']
                self.assertEqual(call['query'].shape, (1, 8))
                self.assertNotIn(context.query_donor, call['metadata']['source_groups'])
                self.assertNotIn('truth', call['metadata'])
                expected = int.from_bytes(hashlib.sha256(('20261208|kang|'+context.case_id).encode()).digest()[:4], 'big')
                self.assertEqual(call['seed'], expected)
            self.assertTrue(all(len(set(c['metadata']['source_groups'])) == 2 for c in provider.calls[8:]))

    def test_failed_native_method_retains_full_design_and_null_ranges_for_that_pair(self):
        result, outputs, providers = self.execute(fail=True)
        first = [r for r in result['comparisons'] if r['comparator'] == COMPARATORS[0]]
        second = [r for r in result['comparisons'] if r['comparator'] == COMPARATORS[1]]
        self.assertTrue(all(r['complete_deletions'] == 0 and r['delta_RMSE_range'] is None for r in first))
        self.assertTrue(all(r['complete_deletions'] == 4 and r['delta_RMSE_range'] is not None for r in second))
        self.assertEqual(len(outputs['fixed-query-reference-effects.json'][COMPARATORS[0]]), 4)
        self.assertEqual(len(providers[COMPARATORS[0]].calls), 32)

    def test_anchor_mismatch_stops_before_any_deleted_context(self):
        cases, base, settings, donors, cache, anchors = complete_fixture()
        providers = {m: RecordingProvider(i, mismatch=i == 0) for i, m in enumerate(COMPARATORS)}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'anchors must replay'):
                run(cases, base, settings, 'kang', directory, cache, providers, anchors)
            self.assertFalse((Path(directory)/'summary.json').exists())
        self.assertTrue(all(len(p.calls) == 8 for p in providers.values()))

    def test_cached_reference_or_identity_mismatch_stops_before_native_calls(self):
        cases, base, settings, donors, original, anchors = complete_fixture()
        for field, value in [('reference_sha256', 'changed'), ('pooled_signature_sha256', 'changed'),
                             ('source_identity_audit', {'leaked': True})]:
            cache = copy.deepcopy(original)
            cache[None, cases[0]['inference'].case_id][field] = value
            providers = {m: RecordingProvider(i) for i, m in enumerate(COMPARATORS)}
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, 'exact raw reference'):
                    run(cases, base, settings, 'kang', directory, cache, providers, anchors)
            self.assertTrue(all(not p.calls for p in providers.values()))

    def test_truth_changes_only_scoring_and_never_native_arguments(self):
        before, _, a = self.execute()
        after, _, b = self.execute(mutate=lambda cases: [{**c, 'truth': np.array([.6, .4])} for c in cases])
        self.assertNotEqual(before['original_RMSE'], after['original_RMSE'])
        for method in COMPARATORS:
            for left, right in zip(a[method].calls, b[method].calls):
                for field in ['query', 'pooled', 'types']:
                    np.testing.assert_array_equal(left[field], right[field])
                np.testing.assert_array_equal(left['counts'].toarray(), right['counts'].toarray())
                self.assertEqual(left['seed'], right['seed'])

    def test_original_primary_trace_grid_rejects_missing_duplicates_or_truth_visibility(self):
        cases, base, settings, donors, cache, _ = complete_fixture()
        rows = [dict(kind='all_ones_refit' if omitted is None else 'whole_cohort_delete_one_refit',
                     omitted=omitted, remaining_donors=[d for d in donors if d != omitted], case_id=case_id, fit=fit)
                for (omitted, case_id), fit in cache.items()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'query-refit-traces.jsonl.gz'
            def write(values):
                with gzip.open(path, 'wt', encoding='utf-8') as stream:
                    for row in values: stream.write(json.dumps(row)+'\n')
            write(rows)
            self.assertEqual(set(primary_traces(directory, cases, donors)), set(cache))
            for values in [rows[:-1], rows+[rows[0]]]:
                write(values)
                with self.assertRaises(ValueError): primary_traces(directory, cases, donors)
            changed = copy.deepcopy(rows); changed[0]['fit']['query_truth_seen_by_inference'] = True
            write(changed)
            with self.assertRaises(ValueError): primary_traces(directory, cases, donors)

    def test_cli_guard_precedes_real_data_imports(self):
        script = Path(__file__).resolve().parents[1]/'scripts/reference_uncertainty/strong_blend.py'
        arguments = ['--dataset', 'kang']
        for name in ['layout', 'source-cache', 'archive-cache', 'rscript', 'storage-root',
                     'layout-sha256', 'expected-source', 'run-id']:
            arguments += ['--'+name, 'absent']
        env = os.environ.copy(); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(script), *arguments], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require Slurm and exact submitted source', result.stderr)


if __name__ == '__main__':
    unittest.main()
