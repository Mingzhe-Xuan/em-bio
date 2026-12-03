import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np


class UnrelatedMetadata:
    pass


class StateMetadataTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional Torch runtime is required")
        self.torch = torch

    def test_numpy_string_keys_with_both_scalar_module_paths(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.pt"
            self.torch.save({np.str_("drug_1"): self.torch.tensor([0., 1.])}, original)
            for core in (b"numpy.core", b"numpy._core"):
                with self.subTest(core=core):
                    path = Path(directory) / (core.decode() + ".pt")
                    with zipfile.ZipFile(original) as reader, zipfile.ZipFile(path, "w") as writer:
                        for member in reader.infolist():
                            data = reader.read(member.filename)
                            if member.filename.endswith("/data.pkl"):
                                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
                                data = data.replace(b"numpy.core.multiarray", core + b".multiarray")
                            writer.writestr(member, data)
                    before = list(self.torch.serialization.get_safe_globals())
                    result = load_condition_map(path)
                    self.assertEqual(type(next(iter(result))), str)
                    self.assertTrue(self.torch.equal(result["drug_1"], self.torch.tensor([0., 1.])))
                    self.assertEqual(self.torch.serialization.get_safe_globals(), before)

    def test_unrelated_global_rejected_before_loading(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.pt"
            self.torch.save({"drug": UnrelatedMetadata()}, path)
            with self.assertRaisesRegex(ValueError, "Unexpected globals"):
                load_condition_map(path)

    def test_non_string_key_or_non_tensor_value_rejected(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            for mapping in ({1: self.torch.ones(2)}, {"drug": [0, 1]}, {}):
                self.torch.save(mapping, path)
                with self.assertRaises(ValueError):
                    load_condition_map(path)

    def test_generic_publisher_reader_does_not_weaken_condition_tensor_contract(self):
        from emfm.adapters.state_metadata import load_condition_map, load_publisher_metadata

        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cell-map.pt'
            self.torch.save({'A549': 4, 'MCF7': 7}, path)
            self.assertEqual(load_publisher_metadata(path), {'A549': 4, 'MCF7': 7})
            with self.assertRaisesRegex(ValueError, 'tensor values'):
                load_condition_map(path)

    def test_exact_chemical_prior_keeps_control_and_positive_identity(self):
        from emfm.adapters.state_metadata import dexamethasone_condition_prior

        labels = ["[('DMSO_TF', 0.0, 'uM')]", *[
            f"[('Dexamethasone', {dose}, 'uM')]" for dose in (0.05, 0.5, 5.0)]]
        mapping = {label: self.torch.eye(6)[i] for i, label in enumerate(labels)}
        prior, provenance = dexamethasone_condition_prior(mapping, width=6)
        np.testing.assert_allclose(prior @ [1, 0, 0, 0], mapping[labels[0]].numpy())
        np.testing.assert_allclose(prior @ [1, .2, .04, 1],
                                   self.torch.stack([mapping[x] for x in labels[1:]]).mean(0).numpy())
        self.assertFalse(provenance['dose_units_aligned'])
        del mapping[labels[1]]
        with self.assertRaisesRegex(ValueError, 'exact condition label missing'):
            dexamethasone_condition_prior(mapping, width=6)
        mapping[labels[1]] = mapping[labels[2]]
        with self.assertRaisesRegex(ValueError, 'reuses'):
            dexamethasone_condition_prior(mapping, width=6)

    def test_condition_prior_file_integrity_before_read(self):
        import json
        from emfm.adapters.state_metadata import load_dexamethasone_prior

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'pert_onehot_map.pt').write_bytes(b'not a valid checkpoint')
            manifest = {'repository': 'arcinstitute/ST-SE-Tahoe',
                        'revision': 'cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293',
                        'assets': [{'filename': 'pert_onehot_map.pt', 'size': 22, 'sha256': '0'*64}]}
            path = folder / 'manifest.json'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'full-file integrity'):
                load_dexamethasone_prior(folder, path)

    def test_numeric_features_and_positive_indicator(self):
        from emfm.models.state_dose_training import dose_covariates

        numeric = dose_covariates([0, 10], [0, .5, 1], 3)
        prior_features = dose_covariates([0, 10], [0, .5, 1], 4)
        np.testing.assert_array_equal(prior_features[:, :3], numeric)
        np.testing.assert_array_equal(prior_features[:, 3], [0, 1, 1])
        with self.assertRaises(ValueError):
            dose_covariates([0, 10], [1], 5)

    def test_panobinostat_prior_preserves_each_published_node_and_legacy_mean(self):
        import copy
        import json
        from emfm.adapters.state_metadata import panobinostat_condition_prior
        from emfm.models.state_dose_training import dose_covariates

        profile=json.loads((Path(__file__).resolve().parents[1]/'configs/panobinostat-published-prior.json').read_text())
        labels=profile['labels'];mapping={label:self.torch.eye(6)[i] for i,label in enumerate(labels)}
        prior,provenance,spec=panobinostat_condition_prior(mapping,profile,width=6)
        features=dose_covariates([0,10,10000],profile['knots_nM'],7,spec)
        np.testing.assert_allclose(features@prior.T,self.torch.eye(6)[:4].numpy(),atol=1e-7)
        self.assertTrue(provenance['dose_units_aligned'])
        mean,_,spec=panobinostat_condition_prior(mapping,profile,'mean',width=6)
        self.assertIsNone(spec)
        np.testing.assert_allclose(mean@[1,.3,.09,1],np.mean([mapping[x].numpy() for x in labels[1:]],axis=0))
        wrong=copy.deepcopy(profile);wrong['target_dose_unit']='uM'
        with self.assertRaisesRegex(ValueError,'unit conversion'):panobinostat_condition_prior(mapping,wrong,width=6)
        del mapping[labels[1]]
        with self.assertRaisesRegex(ValueError,'exact condition label missing'):panobinostat_condition_prior(mapping,profile,width=6)
        mapping[labels[1]]=mapping[labels[2]]
        with self.assertRaisesRegex(ValueError,'reuses'):panobinostat_condition_prior(mapping,profile,width=6)

    def test_panobinostat_integrity_gate_precedes_deserialization(self):
        import json
        from unittest.mock import patch
        from emfm.adapters.state_metadata import load_panobinostat_prior
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);(folder/'pert_onehot_map.pt').write_bytes(b'bad')
            manifest=dict(repository='arcinstitute/ST-SE-Tahoe',revision='cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293',
                assets=[dict(filename='pert_onehot_map.pt',size=3,sha256='0'*64)])
            (folder/'manifest.json').write_text(json.dumps(manifest))
            with patch('emfm.adapters.state_metadata.load_condition_map',side_effect=AssertionError('must remain closed')):
                with self.assertRaisesRegex(ValueError,'full-file integrity'):
                    load_panobinostat_prior(folder,folder/'manifest.json',folder/'missing-profile.json')
