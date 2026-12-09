import json
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.evaluation.shared_amplitude_check.statistics import (
    conditional_fit, conditional_bootstrap, response_projection, split_reproducibility)


class DirectStructureTests(unittest.TestCase):
    def setUp(self):
        self.z = np.repeat(np.arange(3), 2)
        self.a = np.array([[100, 80], [80, 120], [90, 130], [110, 100], [140, 80], [70, 150]])

    def test_exact_common_amplitude_has_zero_both_deviances(self):
        b = self.a*np.repeat([2, 1, 3], 2)[:, None]
        fit = conditional_fit(self.a, b, self.z)
        np.testing.assert_allclose(fit['deviance'], 0, atol=1e-6)
        np.testing.assert_allclose(fit['probability'], np.array([[2/3]*2, [.5]*2, [.75]*2]), atol=1e-7)

    def test_type_interaction_is_separate_from_within_group_failure(self):
        factor = np.repeat([[2, 1], [1, 2], [3, 3]], 2, axis=0)
        fit = conditional_fit(self.a, self.a*factor, self.z)
        self.assertLess(fit['deviance'][0], 1e-6)
        self.assertGreater(fit['deviance'][1], 10)
        self.assertAlmostEqual(sum(fit['deviance'][:2]), fit['deviance'][2])

    def test_within_group_failure_is_detected_without_type_interaction(self):
        a = np.full((6, 2), 100)
        b = a*np.tile([1, 3], 3)[:, None]
        fit = conditional_fit(a, b, self.z)
        self.assertGreater(fit['deviance'][0], 10)
        self.assertLess(fit['deviance'][1], 1e-6)

    def test_type_depth_and_normalization_offsets_do_not_create_interaction(self):
        b = self.a*np.repeat([2, 1, 3], 2)[:, None]*np.array([2, 3])
        fit = conditional_fit(self.a, b, self.z)
        self.assertLess(fit['deviance'][2], 1e-6)

    def test_zero_gene_retained_but_missing_program_support_rejected(self):
        a, b = self.a.copy(), self.a.copy()
        a[0] = b[0] = 0
        self.assertEqual(conditional_fit(a, b, self.z)['active_gene_type_pairs'], 10)
        a[-2:] = b[-2:] = 0
        with self.assertRaisesRegex(ValueError, 'support'):
            conditional_fit(a, b, self.z)
        with self.assertRaises(ValueError):conditional_fit(self.a+.1, self.a, self.z)

    def test_bootstrap_is_reproducible_and_uses_complete_budget(self):
        b = self.a*np.repeat([2, 1, 3], 2)[:, None]
        first = conditional_bootstrap(self.a, b, self.z, repeats=5, seed=72)
        second = conditional_bootstrap(self.a, b, self.z, repeats=5, seed=72)
        self.assertTrue(first['complete']); self.assertEqual(first['qualified_repeats'], 5)
        np.testing.assert_array_equal(first['samples'], second['samples'])
        self.assertEqual(len(first['calibration']), 3)
        self.assertFalse(first['population_inference'])

    def test_failed_bootstrap_refit_does_not_produce_subset_pvalue(self):
        original = conditional_fit(self.a, self.a, self.z)
        with patch('emfm.evaluation.shared_amplitude_check.statistics.conditional_fit',
                   side_effect=[original, ValueError('bad'), original]):
            fit = conditional_bootstrap(self.a, self.a, self.z, repeats=2, seed=91)
        self.assertFalse(fit['complete']); self.assertIsNone(fit['calibration'])
        self.assertEqual(fit['qualified_repeats'], 1); self.assertEqual(len(fit['failures']), 1)

    def test_independent_half_projection_exact_shared_structure(self):
        b = (self.a+1)*np.repeat([2, 1, 3], 2)[:, None]-1
        result = response_projection(self.a, b, self.z, np.arange(1, 7), pseudocount=1)
        self.assertLess(result['energies'][1], 1e-20)
        self.assertLess(result['energies'][2], 1e-20)
        self.assertGreater(result['energies'][0], .1)
        repeated = split_reproducibility(result, result)
        self.assertAlmostEqual(repeated['total_cross_energy'], result['total_energy'])

    def test_cross_half_negative_deviations_are_not_truncated(self):
        b = self.a[::-1]+3
        result = response_projection(self.a, b, self.z, np.ones(6), pseudocount=.5)
        reverse = dict(result)
        for name in ['shared', 'interaction', 'within', 'centered']:
            reverse[name] = -result[name]
        r = split_reproducibility(result, reverse)
        self.assertLess(r['total_cross_energy'], 0)
        self.assertAlmostEqual(r['shared_cross_energy']+r['interaction_cross_energy']+r['within_cross_energy'],
                               r['total_cross_energy'])

    def test_real_data_entry_refuses_outside_slurm_before_opening_inputs(self):
        env = dict(os.environ); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        args = [sys.executable, 'scripts/shared_amplitude_check/run.py']
        for key in ['program-parent', 'program-status', 'state-input', 'state-status', 'storage-root', 'run-id', 'expected-source']:
            args += ['--'+key, 'nonexistent']
        result = subprocess.run(args, capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2); self.assertIn('require Slurm', result.stderr)

    def test_full_eight_donor_input_replay_and_outputs(self):
        from emfm.evaluation.response_evidence.study import response_statistics
        from emfm.evaluation.shared_amplitude_check.study import run
        types = ['t'+str(i) for i in range(6)]
        donors = ['d'+str(i) for i in range(8)]
        settings = dict(donors=donors, types=types, condition='ctrl', M=4, pseudocount=.5,
                        descriptive_pseudocounts=[.1, .5, 1.], bootstrap_repeats=3, seed=17)
        z = np.repeat(np.arange(4), 2); w = np.ones(8)/8
        a = np.arange(48).reshape(8, 6)+100
        b = a*np.repeat([1, 2, 3, 2], 2)[:, None]
        full = response_statistics(2*a, 2*b, z, w, pseudocount=.5)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); parent = root/'parent'; parent.mkdir()
            output = root/'output'; output.mkdir(); states = {}; cases = []
            tables = {n: [] for n in ['heldout_gene_response', 'program_gene_mapping', 'heldout_response']}
            for donor in donors:
                identity = dict(dataset='kang', case_id=donor+'|ctrl', donor=donor, condition='ctrl')
                cases.append(dict(**identity, whole_query_donor_excluded=True, paired_response_available=True))
                for g in range(8):
                    tables['program_gene_mapping'].append(dict(**identity, panel_position=g, gene_position=1000+g,
                        program=int(z[g]), mean_source_relative_RNA=w[g], matched_null_stratum=0))
                    for k, label in enumerate(types):
                        tables['heldout_gene_response'].append(dict(**identity, gene_position=1000+g, type=label,
                            program=int(z[g]), raw_control_count=int(2*a[g,k]), raw_stimulated_count=int(2*b[g,k]),
                            log2_relative_panel_response=float(full['gene_response'][g,k])))
                for m in range(4):
                    for k, label in enumerate(types):
                        tables['heldout_response'].append(dict(**identity, program=m, type=label,
                            log2_relative_panel_response=float(full['program_response'][m,k])))
                folder = root/donor; folder.mkdir(); states[donor] = folder
                splits = []
                for s, state in enumerate(['ctrl', 'stim']):
                    for k, label in enumerate(types):
                        start = 4*(s*6+k)
                        splits.append(dict(donor=donor, condition=state, type=label, disjoint=True,
                            response_cell_positions=[start, start+1], validation_cell_positions=[start+2, start+3],
                            original_cell_support=4))
                audit = dict(original_case=identity['case_id'], types=types, whole_query_donor_excluded=True,
                    training_donors=[d for d in donors if d != donor], response_half_not_used_for_generation=True,
                    gene_positions_sha256=hashlib.sha256(np.arange(1000,1008,dtype='<i8').tobytes()).hexdigest(),
                    independent_cell_split=splits)
                (folder/'input-audit.json').write_text(json.dumps(audit))
                np.savez(folder/'generation-arrays.npz', response_ctrl=a, validation_ctrl=a,
                         response_stim=b, validation_stim=b)
            (parent/'case_evidence.json').write_text(json.dumps(cases))
            for name, rows in tables.items():
                with (parent/(name+'.tsv')).open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
                    writer.writeheader(); writer.writerows(rows)
            result = run(parent, states, settings, output)
            self.assertTrue(result['complete']); self.assertEqual(result['qualified_donor_records'], 8)
            self.assertEqual(len(json.loads((output/'calibration.json').read_text())), 24)
            self.assertFalse(result['bulk_methods_compared']); self.assertFalse(result['population_inference'])
            from emfm.evaluation.shared_amplitude_check.figures import plot
            plot(output, settings)
            self.assertEqual(len(list(output.glob('*.png'))), 4)
            self.assertEqual(len(list(output.glob('*.svg'))), 4)
            np.savez(states[donors[0]]/'generation-arrays.npz', response_ctrl=a+1, validation_ctrl=a,
                     response_stim=b, validation_stim=b)
            with self.assertRaisesRegex(ValueError, 'reconstruct'):
                run(parent, states, settings, output)


if __name__ == '__main__':unittest.main()
