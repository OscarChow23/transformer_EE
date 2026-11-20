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
from transformer_ee.train.loss import linear_combination_loss  # noqa: E402
from transformer_ee.train.train import event_mean  # noqa: E402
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

    def test_bad_configs(self):
        for bad in ({"target": "flat8", "method": "A", "edges": EDGES}, {"target": "edges", "method": "A"},
                    {"target": "edges", "edges": EDGES, "method": "B2n", "cap": 10},
                    {"target": "edges", "edges": {"1": 5, "2": 6}, "method": "A"}, {"target": "x", "method": "A"}):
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
    KW = {"coefficients": [1.0, 1.0], "base_loss_names": ["mean absolute percentage error"] * 2}

    def test_short_last_batch(self):
        rng = np.random.default_rng(2)
        out, tgt = torch.rand(70, 2) + 0.5, torch.rand(70, 2) + 0.5
        w = torch.tensor(rng.uniform(0.1, 3, (70, 1)), dtype=torch.float32)
        w = w / w.mean()
        sizes = [32, 32, 6]
        losses, at = [], 0
        for b in sizes:
            losses.append(linear_combination_loss(out[at:at + b], tgt[at:at + b], weight=w[at:at + b], **self.KW))
            at += b
        whole = linear_combination_loss(out, tgt, weight=w, **self.KW)
        self.assertAlmostEqual(float(event_mean(losses, sizes)), float(whole), places=5)
        self.assertNotAlmostEqual(float(torch.mean(torch.tensor(losses))), float(whole), places=3)

    def test_unweighted_and_block_calls(self):
        out, tgt = torch.rand(8, 2) + 0.5, torch.rand(8, 2) + 0.5
        wgt = torch.rand(8, 2, dtype=torch.float32)
        ones = linear_combination_loss(out, tgt, weight=torch.ones_like(wgt[:, 0:1]), **self.KW)
        self.assertTrue(torch.isfinite(ones))
        one_col = wgt[:, 1:2]  # the weight-block column alone gives the same loss as the old one-column path
        self.assertEqual(float(linear_combination_loss(out, tgt, weight=wgt[:, -1:], **self.KW)),
                         float(linear_combination_loss(out, tgt, weight=one_col, **self.KW)))


if __name__ == "__main__":
    unittest.main()
