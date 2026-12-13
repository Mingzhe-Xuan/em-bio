import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

from emfm.evaluation.dssc_baseline.anchors import inference_batch, reference_anchor_batch
from emfm.evaluation.dssc_baseline.adapter import fit, verified_author


def tiny_reference():
    profile = np.ones((18, 3))
    for j in range(3):profile[j*6:(j+1)*6, j] = np.arange(20, 26)
    source = sparse.csr_matrix(np.tile(profile.T, (2, 1)))
    types = np.tile(np.arange(3), 2)
    groups = np.repeat(['d1', 'd2'], 3)
    query = (profile @ np.array([.2, .3, .5]))[None] * 100
    return query, source, types, groups


class ReferenceAnchorTests(unittest.TestCase):
    def test_anchor_design_is_deterministic_query_independent_and_source_only(self):
        x, source, types, groups = tiny_reference()
        kwargs = dict(count=32, heldout_donor='test-donor', allowed_donors=['d1','d2'])
        batch, meta = reference_anchor_batch(x, source, types, groups, 3, 31, **kwargs)
        repeat, _ = reference_anchor_batch(x, source, types, groups, 3, 31, **kwargs)
        changed, _ = reference_anchor_batch(x*13, source, types, groups, 3, 31, **kwargs)
        np.testing.assert_array_equal(batch, repeat)
        np.testing.assert_array_equal(batch[1:], changed[1:])
        np.testing.assert_array_equal(batch[:1], x)
        np.testing.assert_allclose(batch[1:].sum(axis=1), 1e6)
        self.assertEqual(meta['additional_evaluation_units'], 0)
        self.assertEqual(meta['additional_observed_bulks'], 0)
        self.assertNotIn('test-donor', meta['anchor_reference_donors'])

    def test_heldout_or_unlisted_source_donor_is_rejected(self):
        x, source, types, groups = tiny_reference()
        for heldout, allowed in [('d1',['d1','d2']), ('test-donor',['d1','d3'])]:
            with self.subTest(heldout=heldout, allowed=allowed), self.assertRaisesRegex(ValueError,'donor'):
                reference_anchor_batch(x, source, types, groups, 3, 31,
                    count=32, heldout_donor=heldout, allowed_donors=allowed)

    def test_missing_actual_type_groups_are_not_fabricated(self):
        x, source, types, groups = tiny_reference()
        keep = np.arange(len(types)) != 5
        with self.assertRaisesRegex(ValueError, 'Insufficient actual complete'):
            reference_anchor_batch(x, source[keep], types[keep], groups[keep], 3, 31,
                count=32, heldout_donor='test-donor', allowed_donors=['d1','d2'])

    def test_technical_inputs_bypass_anchor_generation_exactly(self):
        x, source, types, groups = tiny_reference()
        protocol = json.loads(Path('configs/dssc-comparison-v4.json').read_text())
        batch, detail = inference_batch('cellbench', x, source, types, groups, 3, 31, protocol)
        self.assertIs(batch, x)
        self.assertFalse(detail['enabled'])
        for prior, new in [('2','4'),('3','5')]:
            old = json.loads(Path('configs/dssc-comparison-v'+prior+'.json').read_text())
            current = json.loads(Path('configs/dssc-comparison-v'+new+'.json').read_text())
            for key in ['preprocessing','cv','final_fit','seed','primary_readout','additional_readouts']:
                self.assertEqual(old[key], current[key])

    def test_singleton_original_query_with_derived_anchors_runs_native_core(self):
        rscript = shutil.which('Rscript')
        if rscript is None and Path('F:/R-language/R-4.5.2/bin/Rscript.exe').exists():
            rscript = 'F:/R-language/R-4.5.2/bin/Rscript.exe'
        cache = Path('cache/structured-baseline-audit')
        if rscript is None or not (cache/'dssc').exists():
            self.skipTest('Pinned R/source fixture unavailable')
        manifest = json.loads(Path('configs/structured-baseline-audit-v1.json').read_text())
        author = verified_author(cache, manifest)
        x, source, types, groups = tiny_reference()
        batch, _ = reference_anchor_batch(x, source, types, groups, 3, 31,
            count=16, heldout_donor='test-donor', allowed_donors=['d1','d2'])
        protocol = json.loads(Path('configs/dssc-comparison-v4.json').read_text())
        protocol['cv'].update(lambda1=[0], lambda2=[0], lambdaC=[1000], max_iter=30)
        protocol['final_fit'].update(max_iter=200, tolerance=1e-5)
        with tempfile.TemporaryDirectory(prefix='dssc-anchor-',dir='tmp') as temp:
            values, _, _ = fit(batch, source, types, 3, protocol, author, rscript, Path(temp)/'fit', 31)
            for prediction in values.values():
                self.assertEqual(prediction.shape, (17,3))
                self.assertEqual(prediction[:len(x)].shape, (1,3))
                self.assertTrue(np.isfinite(prediction).all())
                np.testing.assert_allclose(prediction.sum(axis=1), 1)


if __name__=='__main__':unittest.main()
