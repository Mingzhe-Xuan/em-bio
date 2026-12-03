import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from emfm.data.prediction_task import (make_prediction_payload, project_gene_samples,
                                      validate_embedding_alignment)
from emfm.data.splits import dose_holdout


class PredictionPayloadTests(unittest.TestCase):
    def setUp(self):
        self.records = [{"cell_id": f"cell{i}", "accepted": True, "drug": "Dex",
                         "dose_encoded": dose, "culture_unit": f"unit{dose}"}
                        for i, dose in enumerate(np.repeat([0., .1, .5, 1., 5., 10., 50., 100.], 8))]
        rng = np.random.default_rng(11)
        self.counts = csr_matrix(rng.poisson(4, size=(64, 12)), dtype=np.float32)
        self.embeddings = rng.normal(size=(64, 6)).astype(np.float32)
        self.rows = np.arange(64)
        self.ids = np.asarray([r["cell_id"] for r in self.records])
        self.lookup = validate_embedding_alignment(self.embeddings, self.rows, self.ids,
                                                  self.rows, self.records, 6)
        self.train, self.query = dose_holdout(self.records, "Dex", 1.)

    def payload(self, counts=None):
        return make_prediction_payload(self.counts if counts is None else counts,
            self.embeddings, self.lookup, self.records, self.train, self.query, genes=8, dimensions=3)

    def test_query_changes_do_not_change_training_and_no_query_embeddings_exported(self):
        train, query = self.payload()
        altered = self.counts.toarray()
        altered[self.query, 0] += 500
        other_train, other_query = self.payload(csr_matrix(altered))
        for key in train:
            np.testing.assert_array_equal(train[key], other_train[key], err_msg=key)
        self.assertFalse(np.array_equal(query["genes"], other_query["genes"]))
        self.assertNotIn("embeddings", query)
        self.assertTrue(set(train["original_rows"]).isdisjoint(query["original_rows"]))
        self.assertNotIn(1., train["doses"])

    def test_pca_projection_replays_reference_and_npz_needs_no_pickle(self):
        train, query = self.payload()
        np.testing.assert_allclose(project_gene_samples(query["genes"], train), query["pca_targets"], atol=1e-5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.npz"
            np.savez_compressed(path, **train)
            with np.load(path, allow_pickle=False) as restored:
                for key in train:
                    np.testing.assert_array_equal(restored[key], train[key])

    def test_embedding_alignment_failures_are_refused(self):
        for embeddings, rows, ids, width in [
                (self.embeddings, self.rows[::-1], self.ids, 6),
                (self.embeddings, self.rows, self.ids[::-1], 6),
                (self.embeddings, self.rows, self.ids, 7),
                (self.embeddings * np.nan, self.rows, self.ids, 6)]:
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    validate_embedding_alignment(embeddings, rows, ids, self.rows, self.records, width)

    def test_condition_or_culture_overlap_is_refused(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            make_prediction_payload(self.counts, self.embeddings, self.lookup, self.records,
                                    self.train, self.train[:2])
        self.records[self.query[0]]["dose_encoded"] = .1
        with self.assertRaisesRegex(ValueError, "Whole doses"):
            self.payload()
        self.records[self.query[0]]["dose_encoded"] = 1.
        self.records[self.query[0]]["culture_unit"] = self.records[self.train[0]]["culture_unit"]
        with self.assertRaisesRegex(ValueError, "Culture"):
            self.payload()

    def test_missing_controls_and_mixed_drugs_are_refused(self):
        positive = [i for i in self.train if self.records[i]["dose_encoded"] > 0]
        with self.assertRaisesRegex(ValueError, "controls"):
            make_prediction_payload(self.counts, self.embeddings, self.lookup, self.records,
                                    positive, self.query, genes=8, dimensions=3)
        self.records[self.query[0]]["drug"] = "BMS"
        with self.assertRaisesRegex(ValueError, "one drug"):
            self.payload()


if __name__ == "__main__":
    unittest.main()
