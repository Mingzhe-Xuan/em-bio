import unittest

import numpy as np

from emfm.adapters import DrugDoseFeatures, require_condition_features


class ConditionFeatureTests(unittest.TestCase):
    def test_query_dose_does_not_refit_scale_or_collapse(self):
        encoder = DrugDoseFeatures().fit(["Dex", "Dex"], [0, 10])
        before = encoder.transform(["Dex", "Dex"], [0, 10])
        query = encoder.transform(["Dex", "Dex"], [1, 1e9])
        np.testing.assert_array_equal(before, encoder.transform(["Dex", "Dex"], [0, 10]))
        self.assertGreater(query[1, 1], 1)
        self.assertFalse(np.array_equal(query[0], before[0]))
        self.assertFalse(np.array_equal(query[0], before[1]))
        # One drug's polynomial block is the same design used by DoseMixtureEM.
        t = np.log1p(1) / np.log1p(10)
        np.testing.assert_allclose(query[0], [1, t, t * t])

    def test_vehicle_identity_and_explicit_condition_coverage(self):
        encoder = DrugDoseFeatures().fit(["Dex", "SAHA"], [0, 0])
        mapping = encoder.condition_map(["ethanol", "dmso"], ["Dex", "SAHA"], [0, 0])
        self.assertFalse(np.array_equal(mapping["ethanol"], mapping["dmso"]))
        self.assertEqual(require_condition_features(mapping, ["ethanol", "dmso"]), 6)
        with self.assertRaisesRegex(ValueError, "Missing condition features"):
            require_condition_features(mapping, ["ethanol", "unmapped_query"])
        with self.assertRaisesRegex(ValueError, "unique"):
            encoder.condition_map(["vehicle", "vehicle"], ["Dex", "SAHA"], [0, 0])

    def test_invalid_inputs_fail_instead_of_using_fallbacks(self):
        with self.assertRaises(RuntimeError):
            DrugDoseFeatures().transform(["Dex"], [0])
        encoder = DrugDoseFeatures().fit(["Dex"], [10])
        for drugs, doses in [(["unknown"], [1]), (["Dex"], [-1]),
                             (["Dex"], [np.nan]), (["Dex"], [np.inf]),
                             ([None], [0]), ([""], [0]), (["Dex"], [[1]])]:
            with self.subTest(drugs=drugs, doses=doses), self.assertRaises(ValueError):
                encoder.transform(drugs, doses)
        for mapping in [{"x": [np.nan]}, {"x": []}, {"x": [[1]]},
                        {"x": [1], "y": [1, 2]}]:
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                require_condition_features(mapping, mapping.keys())


if __name__ == "__main__":
    unittest.main()
