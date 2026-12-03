"""Small tensor tests for vocabulary identity and native strict registration."""

import unittest

try:
    import torch
except ImportError:
    torch = None

from emfm.models.state_embedding import _register_protein_table


@unittest.skipIf(torch is None, "Optional Torch runtime is required for tensor contract checks")
class ProteinTableContractTests(unittest.TestCase):
    def setUp(self):
        self.proteins = {"G1": torch.tensor([1., 2., 3.]), "G2": torch.tensor([4., 5., 6.])}
        self.table = torch.stack(list(self.proteins.values()))
        self.model = torch.nn.Module()
        self.model.pe_embedding = None

    def test_register_then_strict_load_retains_all_rows(self):
        state = {"pe_embedding.weight": self.table.clone()}
        metadata = _register_protein_table(self.model, self.proteins, state, 3)
        result = self.model.load_state_dict(state, strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(self.model.pe_embedding.weight, self.table))
        self.assertFalse(self.model.pe_embedding.weight.requires_grad)
        self.assertEqual(metadata["protein_table_elements"], 6)

    def test_row_order_and_values_must_match(self):
        for saved in [self.table.flip(0), self.table + 0.01]:
            with self.subTest(saved=saved):
                with self.assertRaisesRegex(ValueError, "values/order"):
                    _register_protein_table(self.model, self.proteins, {"pe_embedding.weight": saved}, 3)

    def test_missing_table_wrong_width_and_nonfinite_refused(self):
        for state, width in [({}, 3), ({"pe_embedding.weight": self.table[:1]}, 3),
                             ({"pe_embedding.weight": self.table}, 2),
                             ({"pe_embedding.weight": self.table * float("nan")}, 3)]:
            with self.subTest(width=width, keys=list(state)):
                with self.assertRaises(ValueError):
                    _register_protein_table(self.model, self.proteins, state, width)


if __name__ == "__main__":
    unittest.main()
