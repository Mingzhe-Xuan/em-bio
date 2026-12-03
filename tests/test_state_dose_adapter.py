import unittest
import tempfile
from pathlib import Path

import numpy as np


class StateDoseAdapterTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional Torch runtime is required")
        self.torch = torch
        model = torch.nn.Module()
        model.pert_dim, model.batch_dim, model.gene_dim = 6, 3, 7
        model.pert_encoder = torch.nn.Linear(6, 8)
        model.batch_encoder = torch.nn.Embedding(3, 8)
        model.transformer_backbone = torch.nn.Linear(8, 8)
        model.gene_decoder = torch.nn.Module()
        model.gene_decoder.residual_decoder = False
        model.gene_decoder.decoder = torch.nn.Sequential(
            torch.nn.Linear(4, 5), torch.nn.ReLU(), torch.nn.Linear(5, 7), torch.nn.ReLU())
        self.model = model

    def test_core_and_condition_weights_retained_and_heads_aligned(self):
        from emfm.models.state_dose_adapter import adapt_state_to_dose
        torch, model = self.torch, self.model
        core = {k: v.clone() for k, v in model.transformer_backbone.state_dict().items()}
        original = model.pert_encoder
        batch_mean = model.batch_encoder.weight.mean(dim=0).detach().clone()
        model, new, metadata = adapt_state_to_dose(model, ["B", "A"], np.array([2., 1.]))
        self.assertIs(model.pert_encoder[1], original)
        for k, v in core.items():
            self.assertTrue(torch.equal(v, model.transformer_backbone.state_dict()[k]))
        self.assertTrue(torch.equal(model.batch_encoder.weight[0], batch_mean))
        self.assertEqual(model.gene_names, ["B", "A"])
        self.assertEqual(model.gene_decoder.decoder[-2].out_features, 2)
        self.assertTrue(torch.equal(model.gene_decoder.decoder[-2].bias, torch.tensor([2., 1.])))
        self.assertFalse(metadata["backbone_reinitialized"])
        model.pert_encoder(torch.tensor([[1., .2, .04]])).sum().backward()
        self.assertGreater(torch.count_nonzero(model.pert_encoder[0].weight.grad).item(), 0)
        self.assertTrue(all(p.requires_grad for p in new))

    def test_invalid_gene_schema_and_repeated_adaptation_refused(self):
        from emfm.models.state_dose_adapter import adapt_state_to_dose
        for names, mean in [(["A", "A"], [1., 2.]), (["A"], [np.nan]), (["A"], [-1.]), (["A"], [1., 2.])]:
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    adapt_state_to_dose(self.model, names, mean)
        adapt_state_to_dose(self.model, ["A"], [1.])
        with self.assertRaisesRegex(ValueError, "already"):
            adapt_state_to_dose(self.model, ["A"], [1.])

    def test_task_schema_and_weights_roundtrip_in_safe_checkpoint(self):
        from emfm.models.state_dose_adapter import adapt_state_to_dose
        prior = np.eye(6, 4, dtype=np.float32)
        model, _, metadata = adapt_state_to_dose(self.model, np.asarray(["B", "A"]), [2., 1.],
                                              condition_width=4, condition_prior=prior)
        np.testing.assert_array_equal(model.pert_encoder[0].weight.detach().numpy(), prior)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "task.pt"
            self.torch.save({"adaptation": metadata, "state_dict": model.state_dict()}, path)
            restored = self.torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(restored["adaptation"]["feature_symbols"], ["B", "A"])
            for key, value in model.state_dict().items():
                self.assertTrue(self.torch.equal(value, restored["state_dict"][key]))

    def test_small_training_and_prediction_are_finite_and_restore_mode(self):
        self.small_training_contract()

    def test_small_published_dose_training_prediction_and_calibration_are_finite(self):
        import json
        spec=json.loads((Path(__file__).resolve().parents[1]/'configs/panobinostat-published-prior.json').read_text())['feature_spec']
        self.small_training_contract(spec)

    def small_training_contract(self, spec=None):
        from emfm.models.state_dose_adapter import adapt_state_to_dose
        from emfm.models.state_dose_training import fit_state_task, predict_genes, training_trace_calibration
        torch, model = self.torch, self.model
        model.input_dim = model.output_dim = 4
        model.decoder_loss_weight = 1.
        model.basal_encoder = torch.nn.Linear(4, 8)
        model.project_out = torch.nn.Linear(8, 4)
        model.forward = lambda batch, padded=False: model.project_out(torch.tanh(
            model.transformer_backbone(model.basal_encoder(batch["ctrl_cell_emb"]) + model.pert_encoder(batch["pert_emb"]))))
        model.gene_decoder.forward = lambda x: model.gene_decoder.decoder(x)
        model._compute_distribution_loss = lambda pred, target: ((pred - target)**2).mean(dim=(-2, -1))
        prior=np.eye(6,4,dtype=np.float32)
        if spec is not None:
            prior=np.zeros((6,7),dtype=np.float32);prior[:4,3:]=np.eye(4)
        model, new, _ = adapt_state_to_dose(model, ["B", "A"], [2., 1.], condition_width=prior.shape[1],
                                          condition_prior=prior, condition_spec=spec)
        rng = np.random.default_rng(4)
        training = {"embeddings": rng.normal(size=(20, 4)).astype(np.float32),
                    "genes": rng.uniform(size=(20, 2)).astype(np.float32),
                    "doses": np.repeat([0., 1.], 10)}
        checked = []
        def validate(candidate, step):
            values = predict_genes(candidate, training, .5, 7, seed=0, set_size=8)
            self.assertEqual(values.shape, (7, 2))
            self.assertTrue(np.isfinite(values).all())
            checked.append(step)
            return {"validation_smoke": float(values.mean())}
        fitted = fit_state_task(model, new, training, learning_rate=1e-3, steps=3,
                                warmup_steps=2, set_size=8, checkpoints=[1, 3], on_checkpoint=validate)
        self.assertEqual(checked, [1, 3])
        self.assertTrue(model.training)
        self.assertEqual(len(fitted["curve"]), 2)
        first = predict_genes(model, training, .5, 7, set_size=8)
        np.testing.assert_array_equal(first, predict_genes(model, training, .5, 7, set_size=8))
        with self.assertRaisesRegex(ValueError, "interpolated"):
            predict_genes(model, training, 2., 7, set_size=8)
        training.update(pca_mean=np.zeros(2), pca_components=np.eye(2), pca_variance=np.ones(2))
        scale, calibration = training_trace_calibration(model, training, seed=0, set_size=8)
        self.assertTrue(np.isfinite(scale) and scale >= 0)
        self.assertEqual([x['dose_encoded'] for x in calibration['training_conditions']], [0, 1])
        self.assertTrue(model.training)

    def test_invalid_condition_prior_refused_before_model_mutation(self):
        from emfm.models.state_dose_adapter import adapt_state_to_dose

        original = self.model.pert_encoder
        for prior in (np.zeros((6, 3)), np.full((6, 4), np.nan)):
            with self.assertRaisesRegex(ValueError, 'Condition prior'):
                adapt_state_to_dose(self.model, ['A'], [1.], condition_width=4, condition_prior=prior)
            self.assertIs(self.model.pert_encoder, original)

    def test_published_dose_spec_and_condition_encoder_replay_in_task_checkpoint(self):
        import copy
        import json
        from unittest.mock import patch
        from emfm.models.state_dose_adapter import adapt_state_to_dose, load_adapted_state_task
        from emfm.models.state_dose_training import dose_covariates

        spec=json.loads((Path(__file__).resolve().parents[1]/'configs/panobinostat-published-prior.json').read_text())['feature_spec']
        original=copy.deepcopy(self.model);prior=np.zeros((6,7),dtype=np.float32);prior[:4,3:]=np.eye(4)
        original_condition=self.model.pert_encoder
        model,_,metadata=adapt_state_to_dose(self.model,['B','A'],[2.,1.],condition_width=7,
            condition_prior=prior,condition_spec=spec)
        features=self.torch.tensor(dose_covariates([0,10000],[0,50,500,5000],7,spec),dtype=self.torch.float32)
        expected=original_condition(self.torch.eye(6)[:4]).detach()
        self.torch.testing.assert_close(model.pert_encoder(features),expected)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'task.pt';self.torch.save(dict(adaptation=metadata,state_dict=model.state_dict()),path)
            with patch('emfm.models.state_transition.load_state_transition',return_value=(original,{},{})):
                restored,_=load_adapted_state_task(path,'unused','unused','unused',device='cpu')
            self.assertEqual(restored._emfm_condition_spec,spec)
            self.torch.testing.assert_close(restored.pert_encoder(features),expected)
        with self.assertRaises(ValueError):
            adapt_state_to_dose(copy.deepcopy(original),['A'],[1.],condition_width=7)


if __name__ == "__main__":
    unittest.main()
