import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from emfm.data.sciplex2 import annotate_record, read_observations


def example(label="Dex_0_AC08"):
    drug, dose, well = label.split("_")
    return {"cell_id": "cell1", "top_oligo": label, "perturbation": drug,
            "dose_value": dose, "well": well, "top_to_second_best_ratio": 11,
            "qval_demultiplexing": 0.009, "hash_umis": 31}


class IdentityTests(unittest.TestCase):
    def test_missing_identity_is_never_a_vehicle_control(self):
        record = example()
        record.update(top_oligo=None, perturbation="control")
        result = annotate_record(record, {"Dex_0_AC08"})
        self.assertFalse(result["accepted"])
        self.assertNotIn("is_vehicle", result)

    def test_zero_dose_and_solvent_follow_primary_definitions(self):
        for label, solvent in [("Dex_0_AC08", "Ethanol"), ("BMS_0_AG08", "DMSO")]:
            result = annotate_record(example(label), {label})
            self.assertTrue(result["accepted"])
            self.assertTrue(result["is_vehicle"])
            self.assertEqual(result["solvent"], solvent)

    def test_same_replicate_on_two_plates_is_not_one_culture_unit(self):
        labels = ["Nutlin_100_AA01", "Nutlin_100_BA01"]
        results = [annotate_record(example(label), set(labels)) for label in labels]
        self.assertEqual(results[0]["author_replicate"], results[1]["author_replicate"])
        self.assertNotEqual(results[0]["culture_unit"], results[1]["culture_unit"])
        self.assertNotEqual(results[0]["experimental_stratum"], results[1]["experimental_stratum"])

    def test_harmonized_mismatch_is_rejected(self):
        record = example()
        record["dose_value"] = "100"
        self.assertEqual(annotate_record(record, {record["top_oligo"]})["exclusion_reason"],
                         "harmonized_identity_conflicts_with_primary_hash")

    def test_manifest_anomaly_is_not_silently_corrected(self):
        record = example("SAHA_100_E09")
        result = annotate_record(record, {record["top_oligo"]})
        self.assertEqual(result["exclusion_reason"], "malformed_primary_hash_position")

    def test_qc_strict_boundaries_and_infinite_ratio(self):
        for key, value in [("top_to_second_best_ratio", 10), ("qval_demultiplexing", 0.01),
                           ("hash_umis", 30), ("qval_demultiplexing", float("nan"))]:
            record = example()
            record[key] = value
            self.assertFalse(annotate_record(record, {record["top_oligo"]})["accepted"])
        record = example()
        record["top_to_second_best_ratio"] = float("inf")
        self.assertTrue(annotate_record(record, {record["top_oligo"]})["accepted"])

    def test_duplicate_cell_identifiers_reject_ambiguous_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.h5ad"
            with h5py.File(path, "w") as handle:
                obs = handle.create_group("obs")
                obs.attrs["_index"] = "cell_id"
                obs.create_dataset("cell_id", data=np.asarray([b"same", b"same"]))
                handle.create_dataset("X", data=np.zeros((2, 1)))
            with self.assertRaisesRegex(ValueError, "Duplicate observation"):
                read_observations(path)


if __name__ == "__main__":
    unittest.main()
