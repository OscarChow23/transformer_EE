"""PerSampleFlatWeights through the real polars loaders (num_workers=2): every collated weight in train and
valid batches equals the train-fitted recipe for that row's (trueE, sample); valid is never refitted."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # noqa: E402
from transformer_ee.utils import sampler as smp  # noqa: E402
from test_per_sample_weights import FHC, reference  # noqa: E402

SMOKE = ("/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived/"
         "dataset_transformer_ee_fd_fhc_nonswap_training_v3_split_v3features_smoke.csv")
R05 = ("/data/nova/chow/transformerEE/runs/pc-numu/fhc/pcnumu_fhc_r05_v3data-allsamples_v3features_20261029/"
       "model_6db92fccf53484d786f0c76dbc5a2ed9/input.json")


class LoaderWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        df = pl.read_csv(SMOKE, infer_schema_length=0).sample(n=6000, seed=20261110)
        path = Path(cls.tmp.name) / "slice.csv"
        df.write_csv(path)
        cfg = json.load(open(R05))
        cfg.update(data_path=str(path), num_workers=2, batch_size_train=97, batch_size_valid=31, batch_size_test=50,
                   weight={"name": "PerSampleFlatWeights", "kwargs": {"per_sample": FHC}})
        cls.cfg = json.loads(json.dumps(cfg))  # str keys, as from input.json
        torch.manual_seed(1)
        cls.train, cls.valid, _, _ = get_train_valid_test_dataloader(cls.cfg)
        tr = df.filter(pl.col("split") == "train")
        y, s = tr["trueE"].cast(pl.Float64).to_numpy(), tr["sample"].cast(pl.Int64).to_numpy()
        cls.ref = {}  # independent reference: per-sample fit on the train rows, applied by lookup
        for k, p in FHC.items():
            m = s == int(k)
            cls.ref[int(k)] = (y[m], reference(y[m], p["lo"], p["hi"], p["ease"], p["alpha"]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def expected(self, y32, s):
        """Reference weight for a train row, found by its float32 trueE (the batch tensor is float32)."""
        ys, ws = self.ref[s]
        hit = np.flatnonzero(ys.astype(np.float32) == np.float32(y32))
        self.assertTrue(hit.size, f"trueE {y32} not among sample {s} train rows")
        self.assertTrue(np.allclose(ws[hit], ws[hit[0]]), "ambiguous float32 match with different weights")
        return float(ws[hit[0]])

    def batches(self, loader, n):
        out = []
        for i, b in enumerate(loader):
            if i == n:
                break
            out.append(b)
        return out

    def sample_of(self, scalar):
        names = self.cfg["scalar"]
        cols = [names.index(f"sample{k}") for k in (1, 2, 3)]
        return scalar[:, cols].argmax(1).numpy() + 1  # normalised one-hot: the set flag is the only positive one

    def test_train_batches(self):
        n = 0
        for vec, sca, mask, tgt, w in self.batches(self.train, 6):
            self.assertEqual(tuple(w.shape), (tgt.shape[0], 1))
            for y, s, wi in zip(tgt[:, 0].numpy(), self.sample_of(sca), w[:, 0].numpy()):
                self.assertAlmostEqual(float(wi), self.expected(y, s), delta=1e-6 * max(1.0, float(wi)))
                n += 1
        self.assertGreater(n, 400)

    def test_valid_uses_train_fit(self):
        wt = self.train.dataset.weighter
        self.assertIs(self.valid.dataset.weighter, wt)
        n = 0
        for vec, sca, mask, tgt, w in self.batches(self.valid, 8):
            self.assertEqual(tuple(w.shape), (tgt.shape[0], 1))  # no sampler: one weight column, as before
            y = tgt[:, 0].numpy().astype(np.float64)
            s = self.sample_of(sca)
            np.testing.assert_allclose(w[:, 0].numpy(), wt.getweight(y, s), rtol=1e-6)
            n += len(y)
        self.assertGreater(n, 100)

    def test_cached_item_keeps_its_weight(self):
        ds = self.valid.dataset
        first, second = ds[3], ds[3]
        if ds.use_cache:
            self.assertIn(3, ds.cached)
        self.assertTrue(torch.equal(first[4], second[4]))


class SamplerLoader(unittest.TestCase):
    """A-flat8 sampler through the real loaders (num_workers=2), with one train and one valid row dropped as null:
    train weights 1 and drawn by the sampler; valid weights [rate / mean_valid(rate), train-fitted r08]; test as before.
    (The 6,000-row slice has no S2 train rows at 5.5-6 GeV, which the edges target needs; edges runs in the preflight.)"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        df = pl.read_csv(SMOKE, infer_schema_length=0).sample(n=6000, seed=20261110)
        cfg = json.load(open(R05))
        col = cfg["scalar"][0]
        drop = [int(np.flatnonzero(df["split"].to_numpy() == k)[0]) for k in ("train", "valid")]
        keep = ~pl.Series(np.isin(np.arange(df.height), drop))
        df = df.with_columns(pl.when(keep).then(pl.col(col)).otherwise(None).alias(col))
        path = Path(cls.tmp.name) / "slice.csv"
        df.write_csv(path)
        cfg.update(data_path=str(path), num_workers=2, batch_size_train=97, batch_size_valid=31, batch_size_test=50,
                   seed=1, weight={"name": "PerSampleFlatWeights", "kwargs": {"per_sample": FHC}},
                   sampler={"target": "flat8", "method": "A"})
        cls.cfg = json.loads(json.dumps(cfg))
        cls.train, cls.valid, cls.test, _ = get_train_valid_test_dataloader(cls.cfg)
        rows = {k: df.filter(keep & (pl.col("split") == k)) for k in ("train", "valid")}
        ys = {k: (r["trueE"].cast(pl.Float64).to_numpy(), r["sample"].cast(pl.Int64).to_numpy()) for k, r in rows.items()}
        table = smp.fit_rates(*ys["train"], cls.cfg["sampler"])
        rv = smp.rates_of(table, *ys["valid"])
        cls.want_matched = (rv / rv.mean()).astype(np.float32)
        cls.want_r08 = cls.valid.dataset.weighter.getweight(*ys["valid"])
        cls.n_train = rows["train"].height

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_drawn_with_unit_weights(self):
        self.assertIsInstance(self.train.sampler, smp.BalancedSampler)
        self.assertEqual(len(self.train.dataset), self.n_train)  # the dropped train row is gone
        self.assertEqual(len(self.train.sampler), self.n_train)
        n = 0
        for vec, sca, mask, tgt, w in self.train:
            self.assertEqual(tuple(w.shape), (tgt.shape[0], 1))
            self.assertTrue(torch.all(w == 1))
            n += tgt.shape[0]
        self.assertEqual(n, self.n_train)
        self.assertGreater(self.train.sampler.counts[-1].max(), 1)  # repeats were drawn and served

    def test_valid_matched_then_r08(self):
        w = torch.cat([b[4] for b in self.valid])
        self.assertEqual(w.dtype, torch.float32)
        self.assertEqual(tuple(w.shape), (len(self.want_matched), 2))  # row-aligned after the dropped valid row
        np.testing.assert_array_equal(w[:, 0].numpy(), self.want_matched)
        np.testing.assert_allclose(w[:, 1].numpy(), self.want_r08, rtol=1e-6)

    def test_target_caps_leave_truth_and_sampler_weights_unchanged(self):
        for cap in ({"mode": "step", "threshold": 5., "value": 6.}, {"mode": "clamp", "max": 6.}):
            tr, va, te, _ = get_train_valid_test_dataloader(dict(self.cfg, target_cap=cap))
            self.assertTrue(torch.equal(tr.sampler.rates, self.train.sampler.rates))
            np.testing.assert_array_equal(va.dataset.matched_weights, self.valid.dataset.matched_weights)
            for orig, new in ((self.train, tr), (self.valid, va), (self.test, te)):
                ds = new.dataset
                self.assertTrue(ds.df.equals(orig.dataset.df))
                truth = ds.df.select(self.cfg["target"]).to_numpy()
                indices = np.flatnonzero(truth[:, 0] > 5)[:10]
                self.assertGreater(len(indices), 0)
                for i in indices:
                    item = ds[int(i)]
                    self.assertEqual(len(item), 5)
                    y = truth[i]
                    if new is not te:
                        y = np.where(y > 5., 6., y) if cap["mode"] == "step" else np.minimum(y, 6.)
                    np.testing.assert_array_equal(item[3].numpy(), y.astype(np.float32))
                    self.assertTrue(torch.equal(item[4], orig.dataset[int(i)][4]))
        from transformer_ee.dataloader.target_cap import capped_energy
        y = np.array([4.9, 5., np.nextafter(5., 6.), 5.5, 6., 8.])
        np.testing.assert_array_equal(capped_energy(y, {"mode": "step", "threshold": 5., "value": 6.}),
                                      [4.9, 5., 6., 6., 6., 6.])
        with self.assertRaisesRegex(ValueError, "polars"):
            get_train_valid_test_dataloader(dict(self.cfg, dataframe_type="pandas", target_cap=cap))

    def test_test_set_and_repeated_index(self):
        w = next(iter(self.test))[4]
        self.assertEqual(tuple(w.shape), (w.shape[0], 1))
        ds = self.train.dataset
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(ds[5], ds[5])))


if __name__ == "__main__":
    unittest.main()
