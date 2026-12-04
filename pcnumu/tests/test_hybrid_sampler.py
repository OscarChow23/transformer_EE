"""Unit tests + full-epoch invariant checks for hybrid_beta (sqrt(w) hybrid sampler + TableWeights)."""
import math
import unittest

import numpy as np
import torch

from transformer_ee.train.scheduler import create_scheduler
from transformer_ee.utils import sampler as smp
from transformer_ee.utils.weights import TableWeights


class TestHybridSampler(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        # Synthetic dataset covering all cells across S1, S2, S3
        e_grid = np.r_[0.5, np.arange(1.1, 8.0, 0.25), 9.5]
        y_list, s_list = [], []
        for s_id, mult in ((1, 40), (2, 5), (3, 15)):
            for e in e_grid:
                k = max(2, int(mult * math.exp(-0.4 * max(e - 2.0, 0.0))))
                y_list.append(np.full(k, e))
                s_list.append(np.full(k, s_id))
        self.y = np.concatenate(y_list)
        self.s = np.concatenate(s_list)
        self.cfg = {"target": "edges", "edges": {"1": 5, "23": 8}, "method": "B2n", "merge_samples": [[2, 3]]}
        self.table = smp.fit_rates(self.y, self.s, self.cfg)
        self.n_cells = smp.cell_counts(self.y, self.s)

    def test_beta_1_reproduces_b2n_exact(self):
        r_draw, w_draw = smp.hybrid_draw_and_weight_tables(self.table, self.n_cells, 1.0)
        np.testing.assert_allclose(r_draw, self.table, rtol=1e-12)
        occ = self.n_cells > 0
        np.testing.assert_allclose(w_draw[occ], 1.0, rtol=1e-12)
        # Bit-for-bit identical to the old hard-coded n-extras B2n logic
        rates = torch.as_tensor(smp.rates_of(self.table, self.y, self.s), dtype=torch.float64)
        n = len(rates)
        g_old = torch.Generator().manual_seed(7)
        idx_old = torch.cat([torch.arange(n), torch.multinomial(rates - 1, n, True, generator=g_old)])
        idx_old = idx_old[torch.randperm(len(idx_old), generator=g_old)].numpy().tolist()

        s_hyb = smp.BalancedSampler(smp.rates_of(r_draw, self.y, self.s), "B2n", seed=7)
        self.assertEqual(len(s_hyb), 2 * n)
        self.assertEqual(list(iter(s_hyb)), idx_old)

    def test_fractional_draw_total_exact_expectation(self):
        # Two-event B2n table [1, 3] at beta=0.5: R = 1 + sqrt(3) = 2.73205 -> K = 3 (extra = 1).
        # Exact sampler expectation is q = [1, 2], so w must compensate q (not r_raw = [1, sqrt(3)]).
        table = np.zeros((3, smp.NC), dtype=np.float64)
        n_cells = np.zeros((3, smp.NC), dtype=np.float64)
        table[0, 1], table[0, 2] = 1.0, 3.0
        n_cells[0, 1], n_cells[0, 2] = 1.0, 1.0
        q_draw, w_draw = smp.hybrid_draw_and_weight_tables(table, n_cells, 0.5)
        self.assertAlmostEqual(q_draw[0, 1], 1.0, places=12)
        self.assertAlmostEqual(q_draw[0, 2], 2.0, places=12)
        # K / 2N = 3 / 4 = 0.75 -> q * w must equal 0.75 * [1, 3] = [0.75, 2.25] exactly
        self.assertAlmostEqual(q_draw[0, 1] * w_draw[0, 1], 0.75, places=12)
        self.assertAlmostEqual(q_draw[0, 2] * w_draw[0, 2], 2.25, places=12)
        self.assertAlmostEqual((q_draw[0, 1] * w_draw[0, 1] + q_draw[0, 2] * w_draw[0, 2]) / 3.0, 1.0, places=12)

    def test_table_weights_rejects_invalid_inputs(self):
        _, w_draw = smp.hybrid_draw_and_weight_tables(self.table, self.n_cells, 0.5)
        tw = TableWeights(w_draw)
        with self.assertRaises(ValueError):
            tw.getweight(np.array([[2.0], [3.0]]), np.array([1, 2]))
        with self.assertRaises(ValueError):
            tw.getweight(np.array([-1.0]), np.array([1]))
        with self.assertRaises(ValueError):
            tw.getweight(np.array([float("nan")]), np.array([1]))

    def test_beta_0_reproduces_pure_weights(self):
        r_draw, w_draw = smp.hybrid_draw_and_weight_tables(self.table, self.n_cells, 0.0)
        occ = self.n_cells > 0
        np.testing.assert_allclose(r_draw[occ], 1.0, rtol=1e-12)
        np.testing.assert_allclose(w_draw[occ], self.table[occ] / 2.0, rtol=1e-12)
        s_hyb = smp.BalancedSampler(smp.rates_of(r_draw, self.y, self.s), "B2n", seed=7)
        self.assertEqual(len(s_hyb), len(self.y))
        draws = list(iter(s_hyb))
        self.assertEqual(sorted(draws), list(range(len(self.y))))

    def test_beta_05_invariants_and_table_weights(self):
        r_draw, w_draw = smp.hybrid_draw_and_weight_tables(self.table, self.n_cells, 0.5)
        r_full_ev = smp.rates_of(self.table, self.y, self.s)
        r_draw_ev = smp.rates_of(r_draw, self.y, self.s)
        tw = TableWeights(w_draw)
        w_ev = tw.getweight(self.y, self.s)
        M = float(r_draw_ev.sum())
        c = M / float(r_full_ev.sum())
        np.testing.assert_allclose(r_draw_ev * w_ev, c * r_full_ev, rtol=1e-6)
        self.assertAlmostEqual(float(np.sum(r_draw_ev * w_ev) / M), 1.0, places=5)

        # Indexing with duplicated event indices returns exact event weight
        dup_idx = [0, 0, len(self.y) - 1, 0, len(self.y) - 1]
        for idx in dup_idx:
            self.assertAlmostEqual(tw.getweight(float(self.y[idx]), int(self.s[idx])), float(w_ev[idx]), places=6)

        # Sampler length & scheduler step count match ceil(M / B)
        bs = 64
        samp = smp.BalancedSampler(r_draw_ev, "B2n", seed=1)
        expected_M = int(round(M))
        self.assertEqual(len(samp), expected_M)
        draws = list(iter(samp))
        self.assertEqual(len(draws), expected_M)
        counts = np.bincount(draws, minlength=len(self.y))
        self.assertTrue((counts >= 1).all())
        self.assertAlmostEqual(float(w_ev[draws].mean()), 1.0, delta=0.05)

        steps_per_ep = math.ceil(expected_M / bs)
        dummy = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(dummy.parameters(), lr=1e-4)
        sched_cfg = {"lr_scheduler": {"form": "linear", "amplitude": 0.5, "period_epochs": 10.0, "peak_epoch": 5.0}}
        sched = create_scheduler(sched_cfg, opt, steps_per_ep)
        self.assertIsNotNone(sched)
        # Step through 5 epochs -> should hit peak lr = 1.5e-4
        for _ in range(5 * steps_per_ep):
            opt.step()
            sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1.5e-4, places=7)

    def test_validation_rejects_bad_hybrid_beta(self):
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.assertRaises(ValueError):
                smp.fit_rates(self.y, self.s, dict(self.cfg, hybrid_beta=bad))
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, {"target": "flat8", "method": "A", "hybrid_beta": 0.5})

    def test_rate_power_invariants_and_sampler(self):
        n = smp.cell_counts(self.y, self.s)
        cfg_p = dict(self.cfg, rate_power=0.5)
        r_p = smp.fit_rates(self.y, self.s, cfg_p)
        occ = n > 0
        self.assertTrue((r_p[occ] >= 1.0).all())
        self.assertTrue((r_p[~occ] == 0.0).all())
        K = int(round(float((r_p * n).sum())))
        self.assertAlmostEqual(float((r_p * n).sum()), K, places=6)
        self.assertLess(K, 2 * len(self.y))
        self.assertGreater(K, len(self.y))
        # Exact match with hybrid_draw_and_weight_tables q_draw
        r_full = smp.fit_rates(self.y, self.s, self.cfg)
        q_draw, _ = smp.hybrid_draw_and_weight_tables(r_full, n, 0.5)
        np.testing.assert_allclose(r_p, q_draw, rtol=1e-9, atol=0)
        # Sampler draws exact K events with every event >= 1
        ev_r = smp.rates_of(r_p, self.y, self.s)
        samp = smp.BalancedSampler(ev_r, "B2n", seed=3)
        self.assertEqual(len(samp), K)
        draws = list(iter(samp))
        self.assertEqual(len(draws), K)
        self.assertTrue((np.bincount(draws, minlength=len(self.y)) >= 1).all())
        # rate_power=1.0 reproduces plain B2n
        r_1 = smp.fit_rates(self.y, self.s, dict(self.cfg, rate_power=1.0))
        np.testing.assert_allclose(r_1, r_full, rtol=1e-9, atol=0)

    def test_max_rate_invariants_and_sampler(self):
        n = smp.cell_counts(self.y, self.s)
        cap = 6.0
        cfg_c = dict(self.cfg, max_rate=cap)
        r_c = smp.fit_rates(self.y, self.s, cfg_c)
        occ = n > 0
        self.assertTrue((r_c[occ] >= 1.0 - 1e-9).all())
        self.assertTrue((r_c[occ] <= cap + 1e-9).all())
        self.assertTrue((r_c[~occ] == 0.0).all())
        self.assertAlmostEqual(float((r_c * n).sum()), 2.0 * len(self.y), places=5)
        # Sampler draws exact 2N events with every event >= 1
        ev_r = smp.rates_of(r_c, self.y, self.s)
        samp = smp.BalancedSampler(ev_r, "B2n", seed=4)
        self.assertEqual(len(samp), 2 * len(self.y))
        draws = list(iter(samp))
        self.assertEqual(len(draws), 2 * len(self.y))
        self.assertTrue((np.bincount(draws, minlength=len(self.y)) >= 1).all())

    def test_validation_rejects_bad_rate_power_and_max_rate(self):
        for bad in (0.0, -0.5, 1.5, True, "0.5"):
            with self.assertRaises(ValueError):
                smp.fit_rates(self.y, self.s, dict(self.cfg, rate_power=bad))
        for bad in (2.0, 1.0, -3.0, float("inf"), True, "6"):
            with self.assertRaises(ValueError):
                smp.fit_rates(self.y, self.s, dict(self.cfg, max_rate=bad))
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, {"target": "flat8", "method": "A", "rate_power": 0.5})
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, {"target": "flat8", "method": "A", "max_rate": 6.0})
        # Mutual exclusivity
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, dict(self.cfg, hybrid_beta=0.5, rate_power=0.5))
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, dict(self.cfg, hybrid_beta=0.5, max_rate=6.0))
        with self.assertRaises(ValueError):
            smp.fit_rates(self.y, self.s, dict(self.cfg, rate_power=0.5, max_rate=6.0))


if __name__ == "__main__":
    unittest.main()
