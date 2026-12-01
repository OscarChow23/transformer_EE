"""Balanced sampler: rates equal the studies' on the frozen train counts, rate checks, draws, reducer.
    python -I tests/test_sampler.py"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pcnumu/studies/20261119_sampler-target-options"))
sys.path.insert(0, str(ROOT / "pcnumu/studies/20261120_sampler-trial-spectra"))
import target_options as T  # noqa: E402
import trial_spectra as TS  # noqa: E402
from transformer_ee.train.loss import linear_combination_loss, loss_function  # noqa: E402
from transformer_ee.train.train import validation_losses  # noqa: E402
from transformer_ee.utils import sampler as smp  # noqa: E402

COUNTS = "/data/nova/chow/pcnumu-analysis/studies/20261119_sampler-target-options/counts_{}.npz"
EDGES = {"1": 5, "2": 6, "3": 8}
TRIALS = {"A": {"target": "edges", "edges": EDGES, "method": "A"},
          "A-flat8": {"target": "flat8", "method": "A"},
          "B2n": {"target": "edges", "edges": EDGES, "method": "B2n"},
          "Ccap10": {"target": "edges", "edges": EDGES, "method": "A", "cap": 10}}


def frozen(horn):
    return T.to_cells(np.load(COUNTS.format(horn))["n_train"])


class Rates(unittest.TestCase):
    def test_equal_the_studies(self):  # ties the library to the plan's exposure numbers
        for horn in ("fhc", "rhc"):
            n = frozen(horn)
            want = TS.schemes(n)
            for name, cfg in TRIALS.items():
                r = smp.rate_table(n, cfg)
                np.testing.assert_allclose(r, want[name], rtol=1e-9, atol=0, err_msg=f"{horn} {name}")
                smp.check_rates(n, r, cfg)

    def test_s23_merged(self):
        cfg = dict(TRIALS["B2n"], edges={"23": 8, "1": 5}, merge_samples=[[2, 3]])
        n = frozen("fhc")
        r = smp.rate_table(n, cfg)
        smp.check_rates(n, r, cfg)
        np.testing.assert_array_equal(r[1], r[2])
        np.testing.assert_allclose((r * n).sum(1) / (2 * n.sum()), [.50685, .06971, .42345], atol=.00001)
        self.assertAlmostEqual(r.max(), 34.302, places=3)
        n[1, 18] = 0
        r = smp.rate_table(n, cfg)
        smp.check_rates(n, r, cfg)
        self.assertEqual(r[1, 18], 0.)
        self.assertGreater(r[2, 18], 0.)
        for bad in (dict(cfg, merge_samples=[[1, 2]]), dict(cfg, edges=EDGES)):
            with self.assertRaises(ValueError):
                smp.rate_table(n, bad)

    def test_integer_counts_string_labels(self):
        n = frozen("fhc")
        for cfg in TRIALS.values():
            np.testing.assert_array_equal(smp.rate_table(np.rint(n).astype(int), cfg), smp.rate_table(n, cfg))
        rng = np.random.default_rng(0)
        y, s = rng.uniform(0, 10, 3000), rng.integers(1, 4, 3000)
        cfg = TRIALS["A-flat8"]
        np.testing.assert_array_equal(smp.fit_rates(y, s.astype(str), cfg), smp.fit_rates(y, s, cfg))
        np.testing.assert_array_equal(smp.cell_counts(y, s.astype(str)), smp.cell_counts(y, s))

    def test_check_rates_catches_each_break(self):
        n = frozen("fhc")
        for name, cfg in TRIALS.items():
            r = smp.rate_table(n, cfg)
            broken = r.copy()
            broken[0, 5] *= 1.01  # one cell off: total and shape both wrong
            with self.assertRaises(ValueError, msg=name):
                smp.check_rates(n, broken, cfg)
        r = smp.rate_table(n, TRIALS["Ccap10"])
        with self.assertRaises(ValueError):  # over the cap
            smp.check_rates(n, np.where(r == 10, 11.0, r), TRIALS["Ccap10"])
        r = smp.rate_table(n, TRIALS["B2n"])
        with self.assertRaises(ValueError):  # a rate below 1
            smp.check_rates(n, np.where(r == 1, 0.5, r), TRIALS["B2n"])
        with self.assertRaises(ValueError):  # A given another trial's rates
            smp.check_rates(n, smp.rate_table(n, TRIALS["A-flat8"]), TRIALS["A"])
        empty = n.copy()
        empty[1, 18] = 0  # S2 5.5-6 GeV, inside its flat range
        self.assertEqual((smp.CELL_LO[18], smp.CELL_HI[18]), (5.5, 6.0))
        with self.assertRaises(ValueError):
            smp.rate_table(empty, TRIALS["A"])

    def test_total_preserving_breaks(self):
        """Move draws between two occupied cells (total unchanged): each invariant must catch its own break."""
        n = frozen("fhc")
        def moved(r, a, b, d=0.02):
            r = r.copy()
            dr = d * r[a] * n[a]  # draws moved from cell a to cell b
            r[a] -= dr / n[a]
            r[b] += dr / n[b]
            return r
        cases = [("A", (0, 3), (0, 4)),         # S1 inside its flat range: not flat
                 ("A", (0, 18), (0, 19)),       # S1 held range above its 5 GeV edge
                 ("A", (2, 0), (2, 5)),         # S3 tail below 1 GeV
                 ("A-flat8", (1, 5), (1, 9)),   # flat8 width-and-occupancy share
                 ("B2n", (1, 18), (1, 19)),     # B2n boosted cells not proportional
                 ("Ccap10", (2, 12), (2, 13))]  # cap: uncapped cells not proportional
        for name, a, b in cases:
            cfg = TRIALS[name]
            good = smp.rate_table(n, cfg)
            with self.assertRaises(ValueError, msg=(name, a, b)):
                smp.check_rates(n, moved(good, a, b), cfg)
            if cfg["method"] == "A" and "cap" not in cfg:  # the target itself broken: the invariants, not r == rt
                real = smp.target_rates
                try:
                    smp.target_rates = lambda n_, c_, g=moved(good, a, b): g
                    with self.assertRaises(ValueError, msg=("target", name, a, b)):
                        smp.check_rates(n, moved(good, a, b), cfg)
                finally:
                    smp.target_rates = real

    def test_empty_held_cell_is_valid(self):
        n = frozen("fhc")
        n[0, 20] = 0  # S1 6.5-7 GeV: above S1's 5 GeV edge, so it may be empty
        for name in ("A", "B2n", "Ccap10"):
            smp.check_rates(n, smp.rate_table(n, TRIALS[name]), TRIALS[name])

    def test_bad_configs(self):
        for bad in ({"target": "flat8", "method": "A", "edges": EDGES}, {"target": "edges", "method": "A"},
                    {"target": "edges", "edges": EDGES, "method": "B2n", "cap": 10},
                    {"target": "edges", "edges": {"1": 5, "2": 6}, "method": "A"}, {"target": "x", "method": "A"},
                    {"target": "flat8", "method": "A", "cap": 0.5}, {"target": "flat8", "method": "A", "cap": float("inf")}):
            with self.assertRaises(ValueError, msg=bad):
                smp.rate_table(frozen("fhc"), bad)


class Draws(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.rates = rng.choice([0.2, 1.0, 5.0], 2000)
        self.rates *= len(self.rates) / self.rates.sum()  # A: total N

    def test_lengths_counts_and_seed(self):
        for method, rates in (("A", self.rates), ("B2n", 1 + self.rates)):
            a, b = smp.BalancedSampler(rates, method, 1), smp.BalancedSampler(rates, method, 1)
            e0, e1 = list(a), list(a)
            self.assertEqual(len(e0), len(a))
            self.assertEqual(len(a), (2 if method == "B2n" else 1) * len(rates))
            self.assertEqual(e0, list(b))  # same seed, same draws
            self.assertNotEqual(e0, e1)  # a new draw each epoch
            for e, c in ((e0, a.counts[0]), (e1, a.counts[1])):
                np.testing.assert_array_equal(np.bincount(e, minlength=len(rates)), c)  # counted = yielded
                self.assertEqual(c.size, len(rates))
            self.assertGreater(a.counts[0].max(), 1)
            if method == "B2n":
                self.assertTrue((a.counts[0] >= 1).all())

    def test_expected_draws_match_rates(self):
        for method, rates in (("A", self.rates), ("B2n", 1 + self.rates)):
            s = smp.BalancedSampler(rates, method, 7)
            for _ in range(200):
                list(s)
            mean = np.mean(s.counts, axis=0)
            for level in np.unique(rates):
                m = rates == level
                self.assertAlmostEqual(mean[m].mean() / level, 1, delta=0.02, msg=(method, level))

    def test_global_stream_untouched(self):
        torch.manual_seed(3)
        list(smp.BalancedSampler(self.rates, "A", 1))
        x = torch.rand(1)
        torch.manual_seed(3)
        self.assertEqual(float(x), float(torch.rand(1)))


class Reducer(unittest.TestCase):
    """train.validation_losses, the production validation pass, on unequal batches with a stand-in model."""
    KW = {"coefficients": [1.0, 1.0], "base_loss_names": ["mean absolute percentage error"] * 2}

    class Net(torch.nn.Module):
        def forward(self, vec, sca, msk):  # predictions = the first two scalar columns
            return sca[:, :2]

    def batches(self, w, sizes=(32, 32, 6)):
        rng = np.random.default_rng(2)
        sca, tgt = (torch.tensor(rng.uniform(0.5, 1.5, (70, 2)), dtype=torch.float32) for _ in range(2))
        out, at = [], 0
        for b in sizes:
            sl = slice(at, at + b)
            out.append((torch.zeros(b, 1, 1), sca[sl], torch.zeros(b, 1, dtype=torch.bool), tgt[sl], w[sl]))
            at += b
        return out, sca, tgt

    def historical(self, batches):  # train_LCL's validation reduction at 4f79133 (one weight column)
        losses, comp = [], torch.zeros(2)
        for _, sca, _, tgt, wgt in batches:
            losses.append(linear_combination_loss(sca[:, :2], tgt, weight=wgt, **self.KW))
            for j in range(2):
                comp[j] += 1.0 * loss_function["mean absolute percentage error"](sca[:, j], tgt[:, j], torch.squeeze(wgt))
        return torch.mean(torch.tensor(losses)), comp / len(batches)

    def test_one_column_is_historical(self):
        w = torch.rand(70, 1) + 0.1
        b, _, _ = self.batches(w)
        loss, comp, wb, uw = validation_losses(self.Net(), b, "cpu", self.KW, per_event=False, diag=False)
        old_loss, old_comp = self.historical(b)
        self.assertEqual(float(loss), float(old_loss))
        self.assertTrue(torch.equal(comp, old_comp))
        self.assertIsNone(wb)
        _, _, wb, uw = validation_losses(self.Net(), b, "cpu", self.KW, per_event=False, diag=True)  # log_valid_full
        self.assertEqual(float(wb), float(old_loss))
        self.assertTrue(np.isfinite(float(uw)))

    def test_sampler_columns(self):
        rng = np.random.default_rng(3)
        matched = torch.tensor(rng.uniform(0.1, 3, (70, 1)), dtype=torch.float32)
        matched = matched / matched.mean()
        r08 = torch.tensor(rng.uniform(0.1, 3, (70, 1)), dtype=torch.float32)
        b2, sca, tgt = self.batches(torch.cat([matched, r08], 1))
        loss, comp, wb, uw = validation_losses(self.Net(), b2, "cpu", self.KW, per_event=True, diag=True)
        whole = linear_combination_loss(sca, tgt, weight=matched, **self.KW)
        self.assertAlmostEqual(float(loss), float(whole), places=5)  # per event: the short batch counts as 6 rows
        self.assertAlmostEqual(float(comp.sum()), float(whole), places=5)
        b1, _, _ = self.batches(r08)
        self.assertEqual(float(wb), float(self.historical(b1)[0]))  # r08 column on r08's own reducer, exactly
        ones = linear_combination_loss(sca, tgt, weight=torch.ones(70, 1), **self.KW)
        self.assertAlmostEqual(float(uw), float(ones), places=5)
        self.assertNotAlmostEqual(float(self.historical(self.batches(matched)[0])[0]), float(whole), places=3)


if __name__ == "__main__":
    unittest.main()
