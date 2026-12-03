"""Epoch picking on synthetic histories (no training).   python -I pcnumu/tests/test_epochs.py"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pcnumu.core import epochs  # noqa: E402
from transformer_ee.train.train import MVtrainer  # noqa: E402

# 15 epochs. Checkpoint loss: a lucky dip at epoch 4 (raw pick) inside a curve whose smoothed minimum is near 10-11.
CK = [1.0, 0.8, 0.7, 0.62, 0.50, 0.60, 0.58, 0.56, 0.55, 0.54, 0.53, 0.53, 0.54, 0.56, 0.58]
# Weight-block loss: improves by under 0.1% over epochs 6-10, so r08's rule fires at epoch 10 (window 5).
WB = [1.0, 0.9, 0.8, 0.7, 0.6, 0.6000, 0.5990, 0.5992, 0.5991, 0.5990, 0.59905, 0.5, 0.5, 0.5, 0.5]


class Picks(unittest.TestCase):
    def rows(self, ck=CK, wb=WB):
        return [(e, c, w, 1.0) for e, (c, w) in enumerate(zip(ck, wb))]

    def picks(self, rows, n):
        return epochs.picks(rows, [r[0] for r in rows], n)

    def test_three_rules(self):
        p = self.picks(self.rows(), 15)
        self.assertEqual(p["raw"], 4)
        avg = {e: sum(CK[e - 2:e + 3]) / 5 for e in range(2, 13)}
        self.assertEqual(p["smoothed"], min(avg, key=avg.get))
        self.assertEqual(p["smoothed_value"], min(avg.values()))  # the 5-epoch mean, not the centre epoch's loss
        self.assertNotEqual(p["smoothed"], p["raw"])
        self.assertEqual(p["replay_stop_epoch"], 10)
        self.assertEqual(p["replay_r08"], 6)  # first of the tied lowest values (0.5990 at 6 and 9) up to the stop

    def test_natural_seven_epoch_rule(self):
        rows = [(e, 1., 1., 50. - e) for e in range(50)]
        p = self.picks(rows, 50)
        self.assertEqual((p["unweighted_smoothed_w7"], p["unweighted_smoothed_w7_value"]), (46, 4.))
        self.assertEqual(p["unweighted_smoothed"], 47)
        self.assertIsNone(self.picks(rows[:6], 6)["unweighted_smoothed_w7"])
        self.assertEqual(self.picks(self.rows(), 15)["unweighted_smoothed_w7"], 3)  # earliest tie

    def test_natural_thirteen_epoch_rule(self):
        # 100-epoch monotonically decreasing: last eligible centre is n_ep - 7 = 93, mean over 87..99 is 7.0
        rows = [(e, 1., 1., 100. - e) for e in range(100)]
        p = self.picks(rows, 100)
        self.assertEqual((p["unweighted_smoothed_w13"], p["unweighted_smoothed_w13_value"]), (93, 7.))
        # Non-monotonic 20-epoch curve: dip at epoch 2 is outside eligible centres 6..13; verify exact 13-ep mean
        unw = [0.9, 0.8, 0.05, 0.7, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40,
               0.35, 0.30, 0.32, 0.34, 0.36, 0.38, 0.42, 0.50, 0.60, 0.70]
        rows20 = [(e, 1., 1., u) for e, u in enumerate(unw)]
        p20 = self.picks(rows20, 20)
        avg13 = {e: sum(unw[e - 6:e + 7]) / 13 for e in range(6, 14)}
        want_e = min(avg13, key=lambda k: (avg13[k], k))
        self.assertEqual(p20["unweighted_smoothed_w13"], want_e)
        self.assertAlmostEqual(p20["unweighted_smoothed_w13_value"], avg13[want_e], places=12)
        # Too short (< 13 epochs, including 2-epoch smoke) returns (None, None)
        for n_short in (2, 12):
            ps = self.picks(rows[:n_short], n_short)
            self.assertIsNone(ps["unweighted_smoothed_w13"])
            self.assertIsNone(ps["unweighted_smoothed_w13_value"])
        # Constant tie: picks earliest eligible centre (6)
        self.assertEqual(self.picks(self.rows(), 15)["unweighted_smoothed_w13"], 6)
        # pick_epoch.py OBJECTIVE, SKIP_REASON, and window_info_for wiring
        from pcnumu.eval import pick_epoch
        self.assertEqual(pick_epoch.OBJECTIVE["unweighted_smoothed_w13"], "unweighted_13epoch_mean")
        self.assertEqual(pick_epoch.SKIP_REASON["unweighted_smoothed_w13"], "insufficient epochs")
        self.assertEqual(pick_epoch.window_info_for("unweighted_smoothed_w13", 93, 100),
                         {"window": 13, "last_eligible_centre": True})
        self.assertEqual(pick_epoch.window_info_for("unweighted_smoothed_w13", 92, 100),
                         {"window": 13, "last_eligible_centre": False})

    def test_replay_matches_trainer_rule(self):
        def trainer(loss):  # the real MVtrainer._should_early_stop, called after each epoch as train_LCL does
            t = MVtrainer.__new__(MVtrainer)
            t.early_stopping_enabled, t.early_stopping_window, t.early_stopping_min_delta_pct = True, 5, 0.1
            t.valid_loss_list_per_epoch = []
            for e, v in enumerate(loss):
                t.valid_loss_list_per_epoch.append(torch.tensor(v))
                if t._should_early_stop():  # pylint: disable=W0212
                    return e
            return None
        for loss in (WB, CK, [1 - 0.002 * e for e in range(30)], [1.0] * 8, [float(np.float32(x)) for x in WB]):
            self.assertEqual(epochs.replay_early_stop(loss)[0], trainer(loss))

    def test_never_fires_uses_whole_run(self):
        loss = [1 - 0.01 * e for e in range(12)]
        self.assertEqual(epochs.replay_early_stop(loss), (None, 11))

    def test_refusals_and_short_runs(self):
        with self.assertRaises(ValueError):  # truncated: a timeout after epoch 9 of 15
            self.picks(self.rows()[:10], 15)
        with self.assertRaises(ValueError):  # an ordinary epoch line missing
            epochs.picks(self.rows(), list(range(14)), 15)
        with self.assertRaises(ValueError):
            self.picks(self.rows(ck=CK[:3] + [float("nan")] + CK[4:]), 15)
        p = self.picks(self.rows(CK[:2], WB[:2]), 2)
        self.assertEqual((p["raw"], p["smoothed"], p["replay_r08"]), (1, None, None))

    def test_parse_last_session(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("Start Time: a\nEpoch: 0, valid_full: checkpoint=9.0 weight_block=9.0 unweighted=9.0\nEnd Time: a\n"
                    "Start Time: b\nEpoch: 0, train_loss: 0.5, valid_loss: 0.4\n"
                    "Epoch: 0, valid_full: checkpoint=0.4000000001 weight_block=0.5 unweighted=0.3\n")
        rows, ep, evaluated = epochs.parse_log(f.name)
        self.assertEqual(rows, [(0, 0.4000000001, 0.5, 0.3)])
        self.assertEqual(ep, [0])
        self.assertFalse(evaluated)  # the last session has no End Time yet
        with open(f.name, "a") as g:
            g.write("End Time: b\n")
        self.assertTrue(epochs.parse_log(f.name)[2])
        with open(f.name, "a") as g:  # an epoch after End Time: not a completed evaluation
            g.write("Epoch: 1, train_loss: 0.5, valid_loss: 0.4\n")
        self.assertFalse(epochs.parse_log(f.name)[2])
        with open(f.name, "w") as g:  # End Time without a Start Time
            g.write("Epoch: 0, train_loss: 0.5, valid_loss: 0.4\nEnd Time: x\n")
        self.assertFalse(epochs.parse_log(f.name)[2])
        os.remove(f.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
