import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from emfm.models.diagnostics import fit_record, write_fit_artifacts
from emfm.models.direct_regression import DoseMixtureDirect
from emfm.models.mixture_regression import DoseMixtureEM


class FitDiagnosticTests(unittest.TestCase):
    def test_numerical_objectives_timing_and_exported_predictions_agree(self):
        rng = np.random.default_rng(11)
        doses = np.repeat([0., 1., 10.], 20)
        target = rng.normal(size=(len(doses), 2)) + np.log1p(doses)[:, None]
        for estimator in [DoseMixtureEM, DoseMixtureDirect]:
            with self.subTest(estimator=estimator.__name__):
                model = estimator(components=2, max_iter=8, seed=0).fit(doses, target)
                record = fit_record(model, 0, model.phase_seconds_["total_fit"])
                json.dumps(record, allow_nan=False)
                self.assertEqual(len(record["penalized_objective_history"]),
                                 len(record["objective_elapsed_seconds"]))
                self.assertTrue(all(t >= 0 for t in record["phase_seconds"].values()))
                self.assertTrue(np.all(np.diff(record["objective_elapsed_seconds"]) >= 0))
                objective = (model.log_prob(doses, target).sum()
                             - 0.5 * model.gate_penalty * np.sum(model.gate_**2))
                self.assertAlmostEqual(record["penalized_objective_history"][-1], objective)
                if estimator is DoseMixtureEM:
                    self.assertEqual(len(model.objective_history_), model.iterations_ + 1)
                    self.assertTrue(model.gate_optimizer_reports_)
                else:
                    self.assertEqual(record["objective_history_kind"], "initial_and_final_only")
                    self.assertIn("optimization_success", record)
                with tempfile.TemporaryDirectory() as directory:
                    saved = write_fit_artifacts(directory, "fit", [model], [0], [0.1], 0)
                    self.assertEqual(saved["selected_index"], 0)
                    with np.load(Path(directory) / "fit.parameters.npz", allow_pickle=False) as arrays:
                        replay = DoseMixtureEM(components=int(arrays["components"]),
                                               degree=int(arrays["degree"]))
                        replay.coefficients_ = arrays["coefficients"]
                        replay.variances_ = arrays["variances"]
                        replay.gate_ = arrays["gate"]
                        replay.dose_scale_ = float(arrays["dose_scale"])
                    np.testing.assert_allclose(replay.mean([2.]), model.mean([2.]))
                    np.testing.assert_allclose(replay.sample(2., 20), model.sample(2., 20))
                    np.testing.assert_allclose(replay.log_prob(doses, target), model.log_prob(doses, target))

    def test_invalid_artifact_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for stem, models, seeds, durations, selected in [
                ("../escape", [], [], [], 0), ("fit", [], [], [], 0),
                ("fit", [None], [], [0.1], 0), ("fit", [None], [0], [0.1], 4),
            ]:
                with self.subTest(stem=stem, selected=selected), self.assertRaises(ValueError):
                    write_fit_artifacts(directory, stem, models, seeds, durations, selected)


if __name__ == "__main__":
    unittest.main()
