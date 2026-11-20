"""Epoch picking on synthetic histories (no training).   python -I pcnumu/tests/test_epochs.py"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pcnumu.core import epochs  # noqa: E402

# 15 epochs. Checkpoint loss: a lucky dip at epoch 4 (raw pick) inside a curve whose smoothed minimum is near 10-11.
CK = [1.0, 0.8, 0.7, 0.62, 0.50, 0.60, 0.58, 0.56, 0.55, 0.54, 0.53, 0.53, 0.54, 0.56, 0.58]
# Weight-block loss: improves by under 0.1% over epochs 6-10, so r08's rule fires at epoch 10 (window 5).
WB = [1.0, 0.9, 0.8, 0.7, 0.6, 0.6000, 0.5990, 0.5992, 0.5991, 0.5990, 0.59905, 0.5, 0.5, 0.5, 0.5]


class Picks(unittest.TestCase):
    def rows(self, ck=CK, wb=WB):
        return [(e, c, w, 1.0) for e, (c, w) in enumerate(zip(ck, wb))]

    def test_three_rules(self):
        p = epochs.picks(self.rows(), 15)
        self.assertEqual(p["raw"], 4)
        avg = {e: sum(CK[e - 2:e + 3]) / 5 for e in range(2, 13)}
        self.assertEqual(p["smoothed"], min(avg, key=avg.get))
        self.assertNotEqual(p["smoothed"], p["raw"])
        self.assertEqual(p["replay_stop_epoch"], 10)
        self.assertEqual(p["replay_r08"], 6)  # first of the tied lowest values (0.5990 at 6 and 9) up to the stop

    def test_replay_matches_trainer_rule(self):
        def trainer(loss):  # MVtrainer._should_early_stop, evaluated after each epoch
            for e in range(len(loss)):
                recent = loss[max(0, e - 4):e + 1]
                if len(recent) >= 5 and (recent[0] - min(recent)) / max(abs(recent[0]), 1e-12) * 100 < 0.1:
                    return e
            return None
        for loss in (WB, CK, [1 - 0.002 * e for e in range(30)], [1.0] * 8):
            self.assertEqual(epochs.replay_early_stop(loss)[0], trainer(loss))

    def test_never_fires_uses_whole_run(self):
        loss = [1 - 0.01 * e for e in range(12)]
        self.assertEqual(epochs.replay_early_stop(loss), (None, 11))

    def test_refusals_and_short_runs(self):
        with self.assertRaises(ValueError):  # truncated: a timeout after epoch 9 of 15
            epochs.picks(self.rows()[:10], 15)
        with self.assertRaises(ValueError):
            epochs.picks(self.rows(ck=CK[:3] + [float("nan")] + CK[4:]), 15)
        p = epochs.picks(self.rows(CK[:2], WB[:2]), 2)
        self.assertEqual((p["raw"], p["smoothed"], p["replay_r08"]), (1, None, None))

    def test_parse_last_session(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("Start Time: a\nEpoch: 0, valid_full: checkpoint=9.0 weight_block=9.0 unweighted=9.0\nEnd Time: a\n"
                    "Start Time: b\nEpoch: 0, train_loss: 0.5, valid_loss: 0.4\n"
                    "Epoch: 0, valid_full: checkpoint=0.4000000001 weight_block=0.5 unweighted=0.3\n")
        rows, evaluated = epochs.parse_valid_full(f.name)
        os.remove(f.name)
        self.assertEqual(rows, [(0, 0.4000000001, 0.5, 0.3)])
        self.assertFalse(evaluated)  # the last session has no End Time yet


if __name__ == "__main__":
    unittest.main(verbosity=2)
