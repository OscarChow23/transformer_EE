"""Early-stopped view builder on a synthetic run folder (no training).   python -I pcnumu/tests/test_earlystop_view.py"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from pcnumu.core import epochs  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "mev", os.path.join(HERE, "..", "studies", "20261126_flat-ext-earlystop", "make_earlystop_view.py"))
mev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mev)

# Weight-block = checkpoint loss (non-sampler run). Fires at epoch 10 (window 5, 0.1%); first lowest up to 10 is epoch 6.
WB = [1.0, 0.9, 0.8, 0.7, 0.6, 0.6000, 0.5990, 0.5992, 0.5991, 0.5990, 0.59905, 0.5, 0.5, 0.5, 0.5]
N = len(WB)


def make_src(root, lr_scheduler=None):
    src = os.path.join(root, "src")
    m = os.path.join(src, "model_abc")
    os.makedirs(os.path.join(src, "flattening"))
    os.makedirs(os.path.join(src, "picks", "picked_replay_r08"))
    os.makedirs(m)
    es = dict(enabled=False, window=5, min_delta_pct=0.1)
    cfg = dict(early_stopping=es, model=dict(epochs=N))
    if lr_scheduler:
        cfg["lr_scheduler"] = lr_scheduler
    json.dump(cfg, open(os.path.join(src, "effective_config.json"), "w"))
    json.dump(dict(cfg, save_path=src), open(os.path.join(m, "input.json"), "w"))
    for e in range(N):
        open(os.path.join(m, f"last_model_epoch_{e:04d}.zip"), "wb").write(f"weights of epoch {e}".encode())
    open(os.path.join(m, "trainset_stat.json"), "w").write("{}")
    open(os.path.join(src, "flattening", "f.png"), "wb").write(b"png")
    open(os.path.join(src, "picks", "picked_replay_r08", "result.csv"), "w").write("true_trueE,pred_trueE\n1,1.1\n")
    json.dump(dict(best_model=dict(epoch=4), last_model=dict(epoch=N - 1), latest_checkpoint=dict(epoch=N - 1),
                   keep_last_n_epoch_checkpoints=N), open(os.path.join(m, "checkpoint_metadata.json"), "w"))
    with open(os.path.join(src, "train.log"), "w") as f:
        f.write("Start Time: x\n")
        for e, w in enumerate(WB):
            f.write(f"Epoch: {e}, batch: 0 Loss: 1.0\n")
            f.write(f"Epoch: {e}, train_loss: 1.0000, valid_loss: {w:0.4f}\n")
            f.write(f"Epoch: {e}, valid_full: checkpoint={w!r} weight_block={w!r} unweighted=1.0\n")
        f.write("End Time: y\n")
    rows, ep, _ = epochs.parse_log(os.path.join(src, "train.log"))
    p = epochs.picks(rows, ep, N)
    json.dump(dict(replay_stop_epoch=p["replay_stop_epoch"], picks=dict(replay_r08=dict(epoch=p["replay_r08"]))),
              open(os.path.join(src, "picks", "picks.json"), "w"))
    return src


def build(src, dst):
    with contextlib.redirect_stdout(io.StringIO()):
        mev.main(src, dst)


class EarlyStopView(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = make_src(self.tmp.name)
        self.dst = os.path.join(self.tmp.name, "dst")

    def tearDown(self):
        self.tmp.cleanup()

    def test_view(self):
        build(self.src, self.dst)
        m = os.path.join(self.dst, "model_abc")
        rd = lambda p: open(p, "rb").read()  # noqa: E731
        # checkpoints 0..10 copied byte for byte, nothing beyond the stop
        ck = sorted(f for f in os.listdir(m) if f.startswith("last_model_epoch_"))
        self.assertEqual(ck, [f"last_model_epoch_{e:04d}.zip" for e in range(11)])
        for e in range(11):
            self.assertEqual(rd(os.path.join(m, ck[e])), f"weights of epoch {e}".encode())
        self.assertEqual(rd(os.path.join(m, "best_model.zip")), b"weights of epoch 6")
        self.assertEqual(rd(os.path.join(m, "last_model.zip")), b"weights of epoch 10")
        self.assertEqual(rd(os.path.join(m, "result.csv")),
                         rd(os.path.join(self.src, "picks", "picked_replay_r08", "result.csv")))
        meta = json.load(open(os.path.join(m, "checkpoint_metadata.json")))
        self.assertEqual((meta["best_model"]["epoch"], meta["last_model"]["epoch"]), (6, 10))
        self.assertEqual(meta["best_model"]["validation_loss"], WB[6])
        self.assertEqual(meta["early_stopping"], dict(enabled=True, window=5, min_delta_pct=0.1,
                                                      triggered=True, triggered_epoch=10))
        self.assertEqual(meta["latest_checkpoint"], dict(epoch=10, validation_loss=WB[10], filename="last_model.zip"))
        self.assertEqual(meta["retained_last_model_epoch_checkpoints"], ck)
        for p in (os.path.join(self.dst, "effective_config.json"), os.path.join(m, "input.json")):
            self.assertTrue(json.load(open(p))["early_stopping"]["enabled"])
        self.assertEqual(json.load(open(os.path.join(m, "input.json")))["save_path"], self.src)  # otherwise unchanged
        # train.log is a pure prefix that ends with epoch 10, and re-parses to the same history up to the stop
        log, full = rd(os.path.join(self.dst, "train.log")), rd(os.path.join(self.src, "train.log"))
        self.assertTrue(full.startswith(log))
        rows, ep, evaluated = epochs.parse_log(os.path.join(self.dst, "train.log"))
        self.assertEqual(ep, list(range(11)))
        self.assertEqual([r[2] for r in rows], WB[:11])
        self.assertFalse(evaluated)
        self.assertEqual(epochs.replay_early_stop([r[2] for r in rows]), (10, 6))
        rec = json.load(open(os.path.join(self.dst, "derived.json")))
        self.assertEqual((rec["stop_epoch"], rec["picked_epoch"]), (10, 6))
        self.assertEqual(len(rec["copied"]), 11 + 4)

    def test_rolling_window_and_best_equals_stop(self):
        # keep_last_n 5 (r08's): only epochs 6..10 retained; stop == best (as r08: 21/21) -> no last_model.zip
        m = os.path.join(self.src, "model_abc", "checkpoint_metadata.json")
        json.dump(dict(json.load(open(m)), keep_last_n_epoch_checkpoints=5), open(m, "w"))
        p = os.path.join(self.src, "picks", "picks.json")
        json.dump(dict(replay_stop_epoch=10, picks=dict(replay_r08=dict(epoch=10))), open(p, "w"))
        build(self.src, self.dst)
        out = os.path.join(self.dst, "model_abc")
        names = [f"last_model_epoch_{e:04d}.zip" for e in range(6, 11)]
        self.assertEqual(sorted(f for f in os.listdir(out) if f.startswith("last_model_epoch_")), names)
        self.assertFalse(os.path.exists(os.path.join(out, "last_model.zip")))
        meta = json.load(open(os.path.join(out, "checkpoint_metadata.json")))
        self.assertEqual(meta["retained_last_model_epoch_checkpoints"], names)
        self.assertIsNone(meta["last_model"]["filename"])
        self.assertEqual(meta["latest_checkpoint"], dict(epoch=10, validation_loss=WB[10], filename="best_model.zip"))

    def test_refuses_existing_destination(self):
        os.makedirs(self.dst)
        with self.assertRaises(SystemExit):
            build(self.src, self.dst)

    def test_refuses_lr_scheduler(self):
        src = make_src(os.path.join(self.tmp.name, "lr"), lr_scheduler=dict(form="linear"))
        with self.assertRaises(SystemExit):
            build(src, self.dst)
        self.assertFalse(os.path.exists(self.dst))

    def test_refuses_when_stop_never_fires(self):
        p = os.path.join(self.src, "picks", "picks.json")
        d = json.load(open(p))
        d["replay_stop_epoch"] = None
        json.dump(d, open(p, "w"))
        with self.assertRaises(SystemExit):
            build(self.src, self.dst)


if __name__ == "__main__":
    unittest.main()
