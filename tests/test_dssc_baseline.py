import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

from emfm.evaluation.dssc_baseline.adapter import (
    fit, preprocess, readouts, reference_assignment, source_profile, verified_author)
from emfm.evaluation.dssc_baseline.summary import summarize_readouts


class DSSCReadoutTests(unittest.TestCase):
    def test_optional_detection_filter_keeps_original_and_excludes_unsupported_gene(self):
        reference = np.ones((24, 3))
        for j in range(3):reference[j*8:(j+1)*8, j] = np.arange(20, 28)
        source = sparse.csr_matrix(np.repeat(reference.T, 2, axis=0))
        types = np.repeat(range(3), 2)
        rng = np.random.default_rng(9)
        mix = rng.uniform(.1, 1, (3, 10))
        x = (reference @ mix).T
        x[0, 0] = 0
        settings = json.loads(Path('configs/dssc-comparison-v1.json').read_text())['preprocessing']
        _, _, original, _, _ = preprocess(x, source, types, 3, settings)
        _, _, detected, _, detail = preprocess(x, source, types, 3,
            {**settings, 'require_query_detection_in_all_samples': True})
        self.assertIn(0, original)
        self.assertNotIn(0, detected)
        self.assertTrue(detail['query_detection_filter'])

    def test_capped_or_missing_fold_prevents_complete_rmse(self):
        scores = {name: {'calibrated_MSE': .04, 'uncalibrated_MSE': .09}
                  for name in ['full-rna', 'author-p', 'selected-rna']}
        rows = [dict(dataset='cellbench', directory=str(i), qualified=True, readouts=scores) for i in range(2)]
        self.assertAlmostEqual(summarize_readouts(rows, {'cellbench': 2})[0]['RMSE'], .2)
        rows[1]['qualified'] = False
        self.assertIsNone(summarize_readouts(rows, {'cellbench': 2})[0]['RMSE'])
        with self.assertRaisesRegex(ValueError, 'All original'):
            summarize_readouts(rows[:1], {'cellbench': 2})
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_readouts([rows[0], rows[0]], {'cellbench': 2})

    def test_reference_assignment_handles_six_type_exact_permutation(self):
        rng = np.random.default_rng(23)
        reference = rng.uniform(.1, 3, (20, 6))
        perm = np.array([5, 2, 0, 4, 1, 3])
        order, _ = reference_assignment(reference[:, perm], reference)
        np.testing.assert_array_equal(reference[:, perm][:, order], reference)

    def test_rna_readout_invariant_to_component_scale_and_permutation(self):
        rng = np.random.default_rng(13)
        c = rng.uniform(.1, 3, (20, 3))
        p = rng.uniform(.1, 2, (3, 5))
        retained = np.array([.2, .7, .5])
        original, _, _ = readouts(c, p, c, retained)
        order = np.array([2, 0, 1]); scale = np.array([.1, 7, 2])
        changed, _, _ = readouts(c[:, order] * scale, p[order] / scale[:, None], c, retained)
        np.testing.assert_allclose(original['full-rna'], changed['full-rna'], atol=1e-12)
        np.testing.assert_allclose(original['selected-rna'], changed['selected-rna'], atol=1e-12)
        selected = original['selected-rna']
        np.testing.assert_allclose(original['full-rna'][:, 0] / original['full-rna'][:, 1],
                                   selected[:, 0] / selected[:, 1] * retained[1] / retained[0])

    def test_mean_cpm_reference_does_not_weight_library_depth(self):
        source = sparse.csr_matrix([[10, 2, 1], [1, 8, 1], [1, 2, 10], [2, 2, 15]])
        types = np.array([0, 0, 1, 1])
        original = source_profile(source, types, 2)
        changed = source_profile(source.multiply(np.array([20, 1, 3, 100])[:, None]), types, 2)
        np.testing.assert_allclose(original, changed)

    def test_input_axes_and_singleton_are_rejected(self):
        config = json.loads(Path('configs/dssc-comparison-v1.json').read_text())['preprocessing']
        with self.assertRaisesRegex(ValueError, 'At least two'):
            preprocess(np.ones((1, 20)), sparse.csr_matrix(np.ones((6, 20))), np.repeat(range(3), 2), 3, config)


class DSSCNativeTinyTests(unittest.TestCase):
    def test_source_verified_tiny_cv_fit_without_truth_inputs(self):
        rscript = shutil.which('Rscript')
        if rscript is None and Path('F:/R-language/R-4.5.2/bin/Rscript.exe').exists():
            rscript = 'F:/R-language/R-4.5.2/bin/Rscript.exe'
        manifest = json.loads(Path('configs/structured-baseline-audit-v1.json').read_text())
        cache = Path('cache/structured-baseline-audit')
        if rscript is None or not (cache / 'dssc').exists():
            self.skipTest('Optional pinned local R/source fixture unavailable')
        author = verified_author(cache, manifest)
        rng = np.random.default_rng(17)
        reference = np.ones((18, 3))
        for j in range(3):
            reference[j*6:(j+1)*6, j] = np.arange(20, 26)
        source = sparse.csr_matrix(np.repeat(reference.T, 2, axis=0))
        types = np.repeat(range(3), 2)
        mix = rng.uniform(.2, 1, (3, 10)); mix /= mix.sum(axis=0)
        query = (reference @ mix).T * 100
        protocol = json.loads(Path('configs/dssc-comparison-v1.json').read_text())
        protocol = copy.deepcopy(protocol)
        protocol['cv'].update(lambda1=[.001], lambda2=[.001], lambdaC=[1000], max_iter=50, tolerance=1e-5)
        protocol['final_fit'].update(max_iter=1000, tolerance=1e-5)
        # Relative paths avoid the known Windows C-locale/non-ASCII path issue.
        with tempfile.TemporaryDirectory(prefix='dssc-tiny-', dir='tmp') as temp:
            output = Path(temp) / 'fit'
            predictions, _, detail = fit(query, source, types, 3, protocol, author, rscript, output, 17)
            self.assertEqual(detail['native']['cv_fits'], 2)
            self.assertGreater(detail['native']['lambda1'], 0)
            self.assertGreater(detail['native']['lambda2'], 0)
            for values in predictions.values():
                self.assertEqual(values.shape, (10, 3))
                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_allclose(values.sum(axis=1), 1)
            self.assertEqual(set(p.name for p in output.iterdir() if p.suffix == '.tsv'),
                             {'queries.tsv', 'reference.tsv', 'C.tsv', 'P.tsv', 'P-author-normalized.tsv'})


if __name__ == '__main__':
    unittest.main()
