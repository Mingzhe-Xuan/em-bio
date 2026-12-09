import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from test_reference_uncertainty_strong_blend import complete_fixture, RecordingProvider
from emfm.evaluation.reference_uncertainty.strong_blend import run, COMPARATORS
from emfm.evaluation.reference_uncertainty.collection import read_score_rows
from emfm.evaluation.reference_uncertainty.strong_collection import validated_effects, plot_effects


class StrongReferenceCollectionTests(unittest.TestCase):
    def fixture(self, fail=False):
        cases, base, settings, _, cache, anchors = complete_fixture()
        providers = {m: RecordingProvider(i, fail=fail and i == 0) for i, m in enumerate(COMPARATORS)}
        with tempfile.TemporaryDirectory() as folder:
            summary = run(cases, base, settings, 'kang', folder, cache, providers, anchors)
            before = read_score_rows(Path(folder)/'anchor-query-scores.tsv')
            after = read_score_rows(Path(folder)/'query-scores.tsv')
        return summary, before, after, base['datasets']['kang']

    def test_all_rows_replay_both_comparators_and_both_estimands(self):
        summary, before, after, rule = self.fixture()
        result = validated_effects(summary, before, after, rule)
        self.assertEqual(result['comparisons'], summary['comparisons'])
        self.assertTrue(result['all_original_rows_scored'])
        self.assertFalse(result['population_confidence_interval'])
        self.assertEqual(len(result['effects']), 2)
        self.assertTrue(all(len(e) == 4 for effects in result['effects'].values() for e in effects.values()))

    def test_missing_duplicate_foreign_or_changed_condition_rows_rejected(self):
        summary, before, after, rule = self.fixture()
        for values in [after[:-1], after+[after[0]], [{**after[0], 'method': 'other'}, *after[1:]],
                       [{**after[0], 'donor': 'other'}, *after[1:]]]:
            with self.assertRaises(ValueError): validated_effects(summary, before, values, rule)
        with self.assertRaises(ValueError): validated_effects(summary, before[:-1], after, rule)
        changed = [{**r, 'condition': 'changed'} for r in before]
        with self.assertRaises(ValueError): validated_effects(summary, changed, after, rule)

    def test_changed_prediction_truth_or_mse_cannot_support_declared_range(self):
        summary, before, after, rule = self.fixture()
        for field, value in [('prediction', '[0.9,0.1]'), ('truth', '[0.6,0.4]'),
                             ('MSE', '0.5'), ('qualified', '1'),
                             ('weight', '0.99'), ('weight', 'nan'), ('empirical_copies', '2')]:
            changed = copy.deepcopy(after); changed[0][field] = value
            with self.assertRaises(ValueError): validated_effects(summary, before, changed, rule)

    def test_failed_pair_keeps_all_donors_and_null_ranges_without_censoring_other_pair(self):
        summary, before, after, rule = self.fixture(fail=True)
        result = validated_effects(summary, before, after, rule)
        for row in result['comparisons']:
            if row['comparator'] == COMPARATORS[0]:
                self.assertEqual(row['complete_deletions'], 0)
                self.assertIsNone(row['delta_RMSE_range'])
            else:
                self.assertEqual(row['complete_deletions'], 4)
                self.assertIsNotNone(row['delta_RMSE_range'])
        changed = copy.deepcopy(after)
        row = next(r for r in changed if r['qualified'] == 'False')
        row['MSE'] = '0.001'
        with self.assertRaises(ValueError): validated_effects(summary, before, changed, rule)

    def test_forged_summary_ranges_anchors_ci_claims_or_fitting_counts_rejected(self):
        summary, before, after, rule = self.fixture()
        for field, value in [('population_confidence_interval', True),
                             ('primary_refits_repeated', True), ('new_native_author_calls', 1)]:
            changed = copy.deepcopy(summary); changed[field] = value
            with self.assertRaises(ValueError): validated_effects(changed, before, after, rule)
        changed = copy.deepcopy(summary); changed['comparisons'][0]['delta_MSE_range'] = [-.99, -.98]
        with self.assertRaises(ValueError): validated_effects(changed, before, after, rule)
        changed = copy.deepcopy(summary); changed['original_RMSE'][COMPARATORS[0]] = .99
        with self.assertRaises(ValueError): validated_effects(changed, before, after, rule)
        changed['original_RMSE'][COMPARATORS[0]] = float('nan')
        with self.assertRaises(ValueError): validated_effects(changed, before, after, rule)

    def test_complete_tiny_scientific_figures_keep_both_estimands_and_failed_units(self):
        summary, before, after, rule = self.fixture(fail=True)
        result = validated_effects(summary, before, after, rule)
        with tempfile.TemporaryDirectory() as folder:
            names = plot_effects(dict(kang=result, baron=copy.deepcopy(result)), folder)
            self.assertEqual(len(names), 4)
            for name in names:
                content = (Path(folder)/name).read_bytes()
                if name.endswith('.pdf'):
                    self.assertTrue(content.startswith(b'%PDF'))
                else:
                    self.assertIn(b'original queries fixed', content)
                    self.assertIn(b'query cohort also deleted', content)
                    if name.startswith(COMPARATORS[0]):
                        self.assertTrue(b'failed' in content, 'Failed comparator units must remain visible')
                    else:
                        self.assertFalse(b'failed' in content, 'A complete comparator must not acquire failures')
            with self.assertRaises(ValueError): plot_effects(dict(kang=result), folder)

    def test_cli_slurm_guard_precedes_reading_real_producers(self):
        script = Path(__file__).resolve().parents[1]/'scripts/reference_uncertainty/collect_strong_blend.py'
        env = os.environ.copy(); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(script), '--storage-root', 'absent',
            '--expected-source', 'absent', '--run-id', 'absent'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require Slurm and exact source', result.stderr)


if __name__ == '__main__':
    unittest.main()
