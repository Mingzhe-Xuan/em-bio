import sys
import types
import unittest

from emfm.models.state_transition import _alias_modules, _verify_loaded_tensors


class LegacyModuleAliasTests(unittest.TestCase):
    def tearDown(self):
        for key in ("_emfm_test_alias", "_emfm_test_alias2"):
            sys.modules.pop(key, None)

    def test_alias_preserves_identical_module_object(self):
        module = types.ModuleType("_emfm_original")
        _alias_modules({"_emfm_test_alias": module})
        self.assertIs(sys.modules["_emfm_test_alias"], module)
        _alias_modules({"_emfm_test_alias": module})

    def test_conflict_is_refused_before_any_binding(self):
        old, new = types.ModuleType("old"), types.ModuleType("new")
        sys.modules["_emfm_test_alias"] = old
        with self.assertRaisesRegex(ValueError, "conflicts"):
            _alias_modules({"_emfm_test_alias2": new, "_emfm_test_alias": new})
        self.assertIs(sys.modules["_emfm_test_alias"], old)
        self.assertNotIn("_emfm_test_alias2", sys.modules)


class SavedTensorConsistencyTests(unittest.TestCase):
    def test_shared_parameter_inconsistent_values_are_refused(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional Torch runtime is required")
        model = torch.nn.Module()
        model.one = torch.nn.Linear(2, 2)
        model.two = model.one
        state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state, strict=True)
        _verify_loaded_tensors(model, state)
        state["two.weight"] += 1
        model.load_state_dict(state, strict=True)
        with self.assertRaisesRegex(ValueError, "differs"):
            _verify_loaded_tensors(model, state)


if __name__ == "__main__":
    unittest.main()
