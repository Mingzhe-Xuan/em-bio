import unittest

import numpy as np

from emfm.data.splits import dose_holdout
from emfm.models.mixture_regression import DoseMixtureEM


class MixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.doses = np.repeat([0., 1., 5.], 80)
        cls.target = (rng.choice([-3., 3.], len(cls.doses)) + 0.5 * np.log1p(cls.doses)
                      + rng.normal(scale=0.2, size=len(cls.doses)))[:, None]

    def test_recovers_two_modes_in_unseen_dose_distribution(self):
        model = DoseMixtureEM(degree=1, seed=3).fit(self.doses, self.target)
        samples = model.sample(2., 2000, seed=5)[:, 0]
        expected_shift = 0.5 * np.log1p(2.)
        self.assertLess(np.mean(np.abs(samples - expected_shift) < 1), 0.05)
        self.assertLess(abs(samples.mean() - expected_shift), 0.3)
        self.assertTrue(np.all(np.diff(model.objective_history_) >= -1e-7))
        self.assertTrue(np.isfinite(model.log_prob(self.doses, self.target)).all())

    def test_single_component_and_variance_floor(self):
        model = DoseMixtureEM(components=1, degree=1, variance_floor=0.1).fit(
            np.arange(8.), np.zeros((8, 2)))
        self.assertTrue(np.all(model.variances_ >= 0.1))
        np.testing.assert_allclose(model.mean([0., 100.]), 0., atol=1e-10)

    def test_seed_reproducibility_and_invalid_inputs(self):
        first = DoseMixtureEM(seed=5).fit(self.doses, self.target)
        second = DoseMixtureEM(seed=5).fit(self.doses, self.target)
        np.testing.assert_allclose(first.sample(2, 20, seed=7), second.sample(2, 20, seed=7))
        with self.assertRaises(ValueError):
            first.mean([-1.])
        with self.assertRaises(ValueError):
            DoseMixtureEM().fit([0., 1.], np.asarray([[1.], [np.nan]]))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.records = [{"cell_id": f"{plate}-{dose}-{i}", "accepted": True, "drug": "Dex",
                         "dose_encoded": dose, "culture_plate": plate,
                         "culture_unit": f"{plate}:{dose}"}
                        for plate in ["A", "B"] for dose in [0., 1., 5.] for i in range(2)]

    def test_entire_dose_is_held_out(self):
        train, test = dose_holdout(self.records, "Dex", 1.)
        self.assertTrue(all(self.records[i]["dose_encoded"] != 1. for i in train))
        self.assertTrue(all(self.records[i]["dose_encoded"] == 1. for i in test))

    def test_cross_plate_split_and_empty_split_rejection(self):
        train, test = dose_holdout(self.records, "Dex", 1., training_plate="A")
        self.assertTrue(all(self.records[i]["culture_plate"] == "A" for i in train))
        self.assertTrue(all(self.records[i]["culture_plate"] == "B" for i in test))
        with self.assertRaises(ValueError):
            dose_holdout(self.records, "unseen-drug", 1.)


if __name__ == "__main__":
    unittest.main()
