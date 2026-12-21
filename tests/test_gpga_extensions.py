"""Unit and integration tests for `emfm.evaluation.gpga_extensions`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emfm.evaluation.gpga_extensions import (
    fit_panel_auto_M,
    fit_panel_with_M,
    fit_reference_stage,
    gpga_bootstrap_ci,
    select_M_lodo_cv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts" / "gpga_extensions") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "gpga_extensions"))

from run_real_panel import run_real_panel


def _make_toy_panel(seed: int = 123, G: int = 80, K: int = 3, S: int = 4, M_true: int = 4):
    rng = np.random.default_rng(seed)
    groups = np.arange(G) % M_true
    base = rng.lognormal(0.0, 0.8, size=(G, K))
    for k in range(K):
        base[(np.arange(G) // M_true) % K == k, k] *= 3.0
    ref_shift = np.exp(rng.normal(0.0, 0.6, size=(M_true, S)))
    source = [rng.poisson(100.0 * base[:, k : k + 1] * ref_shift[groups, :]).astype(int) for k in range(K)]

    u_true = np.array([0.5, 0.3, 0.2]) if K == 3 else np.full(K, 1.0 / K)
    target_shift = np.exp(rng.normal(0.0, 0.7, size=(M_true, 1)))[groups, :]
    phi_base = base / base.sum(axis=0, keepdims=True)
    adapted = phi_base * target_shift * u_true[None, :]
    q_true = adapted.sum(axis=0)
    q_true = q_true / q_true.sum()
    p_bulk = adapted.sum(axis=1)
    p_bulk = p_bulk / p_bulk.sum()
    query = rng.multinomial(150_000, p_bulk).astype(int)
    return source, query, q_true


class GPGAExtensionsTest(unittest.TestCase):
    def test_fit_panel_with_M_arbitrary_program_counts(self):
        source, query, q_true = _make_toy_panel(seed=11)
        for m in (1, 2, 4):
            weights, labels = fit_panel_with_M(source, query, identity=f"unit_M{m}", num_programs=m)
            self.assertEqual(weights.shape, (1, 3))
            self.assertEqual(labels.shape, (80,))
            self.assertAlmostEqual(float(weights[0].sum()), 1.0, places=6)
            self.assertTrue(np.all(weights >= 0.0))
            if m == 1:
                self.assertTrue(np.all(labels == 0))
        w1, _ = fit_panel_with_M(source, query, identity="cmp_m1", num_programs=1)
        w4, _ = fit_panel_with_M(source, query, identity="cmp_m4", num_programs=4)
        err1 = float(np.sqrt(np.mean((w1[0] - q_true) ** 2)))
        err4 = float(np.sqrt(np.mean((w4[0] - q_true) ** 2)))
        self.assertLess(err4, err1)

    def test_select_M_lodo_cv_parsimony_ragged_and_validation(self):
        source, _, _ = _make_toy_panel(seed=22, S=4, M_true=4)
        cv = select_M_lodo_cv(
            source,
            candidates=(1, 2, 4),
            n_pseudo_per_donor=2,
            parsimony_se=1.0,
            identity="unit_lodo",
            seed=22,
        )
        self.assertIn(cv["best_M"], (1, 2, 4))
        self.assertIn(cv["best_M_min"], (1, 2, 4))
        self.assertLessEqual(cv["best_M"], cv["best_M_min"])
        self.assertAlmostEqual(sum(cv["bma_weights"].values()), 1.0, places=6)
        self.assertLess(cv["cv_rmse_by_M"][4], cv["cv_rmse_by_M"][1])
        self.assertTrue(cv["use_paired_se"])
        self.assertIn("paired_se_by_M", cv)
        self.assertAlmostEqual(cv["paired_se_by_M"][cv["best_M_min"]], 0.0, places=12)

        # Ragged multi-source panel with min(S_k) == 3 works cleanly
        ragged = [source[0], source[1][:, :3], source[2]]
        cv_rag = select_M_lodo_cv(ragged, candidates=(1, 2), n_pseudo_per_donor=2, identity="unit_rag", seed=22)
        self.assertTrue(cv_rag["ragged_sources"])
        self.assertEqual(cv_rag["n_donors"], 3)

        # Reject < 3 donors
        with self.assertRaises(ValueError):
            select_M_lodo_cv([x[:, :2] for x in source], candidates=(1, 2))

    def test_fit_panel_auto_M_strategies(self):
        source, query, _ = _make_toy_panel(seed=55, S=4, M_true=4)
        for strat in ("parsimony", "min", "bma"):
            out = fit_panel_auto_M(
                source,
                query,
                identity=f"unit_auto_{strat}",
                candidates=(1, 2, 4),
                strategy=strat,
                n_pseudo_per_donor=2,
                seed=55,
            )
            self.assertEqual(out["weights"].shape, (1, 3))
            self.assertAlmostEqual(float(out["weights"][0].sum()), 1.0, places=6)
            self.assertTrue(np.all(out["weights"] >= 0.0))


    def test_fit_panel_auto_M_small_sample_guard(self):
        source, query, _ = _make_toy_panel(seed=66, S=3, M_true=4)
        out_guard = fit_panel_auto_M(
            source,
            query,
            identity="unit_guard_default",
            candidates=(1, 2, 4),
            strategy="parsimony",
            min_donors_for_cv=4,
            fallback_M=4,
        )
        self.assertTrue(out_guard["small_sample_fallback"])
        self.assertEqual(out_guard["selected_M"], 4)
        self.assertAlmostEqual(float(out_guard["weights"][0].sum()), 1.0, places=6)

        out_force = fit_panel_auto_M(
            source,
            query,
            identity="unit_guard_override",
            candidates=(1, 2, 4),
            strategy="parsimony",
            min_donors_for_cv=3,
            n_pseudo_per_donor=2,
            seed=66,
        )
        self.assertFalse(out_force["small_sample_fallback"])
        self.assertIn(out_force["selected_M"], (1, 2, 4))

    def test_gpga_bootstrap_ci_gene_and_read_modes(self):
        source, query, _ = _make_toy_panel(seed=33)
        stage1 = fit_reference_stage(source, identity="unit_boot", num_programs=4)

        gb1 = gpga_bootstrap_ci(query, stage1, n_boot=12, alpha=0.05, seed=99, mode="gene")
        gb2 = gpga_bootstrap_ci(query, stage1, n_boot=12, alpha=0.05, seed=99, mode="gene")
        rb = gpga_bootstrap_ci(query, stage1, n_boot=12, alpha=0.05, seed=99, mode="read")

        for out in (gb1, rb):
            self.assertGreater(out["n_converged"], 0)
            self.assertEqual(out["weights"].shape, (3,))
            self.assertAlmostEqual(float(out["weights"].sum()), 1.0, places=6)
            self.assertTrue(np.all(out["ci_low"] <= out["ci_high"] + 1e-12))
            self.assertTrue(np.all(out["boot_se"] >= 0.0))

        np.testing.assert_allclose(gb1["ci_low"], gb2["ci_low"], atol=1e-12)
        np.testing.assert_allclose(gb1["ci_high"], gb2["ci_high"], atol=1e-12)

    def test_run_real_panel_cli_end_to_end(self):
        source, query, q_true = _make_toy_panel(seed=44, S=4, M_true=4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_npz = tmp_dir / "toy_panel.npz"
            out_dir = tmp_dir / "out"
            np.savez_compressed(
                in_npz,
                queries=query[None, :],
                truth=q_true[None, :],
                **{f"source_{k}": x for k, x in enumerate(source)},
            )
            summary = run_real_panel(
                in_npz,
                out_dir,
                candidates=[1, 2, 4],
                n_pseudo_per_donor=2,
                n_boot=10,
                seed=44,
                identity="toy_cli",
            )
            self.assertTrue((out_dir / "panel_extension_fit.npz").exists())
            self.assertTrue((out_dir / "summary.json").exists())
            loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["selected_M"], summary["selected_M"])
            self.assertIn("rmse_selected_M_pct", loaded)
            self.assertIn("empirical_ci_coverage_pct", loaded)


if __name__ == "__main__":
    unittest.main()
