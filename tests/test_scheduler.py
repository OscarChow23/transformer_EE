"""lr_scheduler with a real AdamW, stepped once per update as train.py does.   python -I tests/test_scheduler.py"""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_ee.train.scheduler import create_scheduler  # noqa: E402

BLUE = {"form": "log", "amplitude": 0.7, "period_epochs": 10, "peak_epoch": 5}
RED = {"form": "log", "amplitude": 1.0, "period_epochs": 10, "peak_epoch": 5}
FLIPGREEN = {"form": "linear", "amplitude": 0.9, "period_epochs": 25, "peak_epoch": 12.5}


def lr_at_epochs(sc, epochs, steps_per_epoch=1063):  # 1063 = FHC batches per epoch
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sch = create_scheduler({"lr_scheduler": sc}, opt, steps_per_epoch)
    out = {}
    for step in range(max(epochs) * steps_per_epoch + 1):
        if step % steps_per_epoch == 0 and step // steps_per_epoch in epochs:
            out[step // steps_per_epoch] = opt.param_groups[0]["lr"]
        opt.step()
        sch.step()
    return out


class TestScheduler(unittest.TestCase):
    def test_plan_values(self):  # plan r08-comparisons-20261119, section 2; all end low at epoch 50
        for sc, want in ((BLUE, {0: 2e-5, 5: 5e-4, 10: 2e-5, 50: 2e-5}),
                         (RED, {0: 1e-5, 5: 1e-3, 10: 1e-5, 50: 1e-5}),
                         (FLIPGREEN, {0: 1e-5, 25: 1e-5, 50: 1e-5})):
            got = lr_at_epochs(sc, set(want))
            for e, lr in want.items():
                self.assertAlmostEqual(got[e] / lr, 1, delta=0.005, msg=(sc, e))

    def test_flipgreen_is_the_written_formula(self):  # 1e-4 - 9e-5 cos(2 pi t / 25)
        got = lr_at_epochs(FLIPGREEN, {3, 12, 37})
        for e, lr in got.items():
            self.assertAlmostEqual(lr, 1e-4 - 9e-5 * math.cos(2 * math.pi * e / 25), places=15)

    def test_no_block_and_bad_blocks(self):
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        self.assertIsNone(create_scheduler({}, opt, 10))
        for bad in (dict(BLUE, form="cos"), dict(BLUE, period_epochs=0), dict(FLIPGREEN, amplitude=1.0)):
            with self.assertRaises(ValueError):
                create_scheduler({"lr_scheduler": bad}, opt, 10)


if __name__ == "__main__":
    unittest.main()
