import os
import unittest
import numpy as np
import polars as pl

from transformer_ee.utils.event_hash import assign_hash_split
from transformer_ee.dataloader.load import get_train_valid_test_dataloader
from pcnumu.core import data as pcnumu_data

SMOKE_FHC = (
    "/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived/"
    "dataset_transformer_ee_fd_fhc_nonswap_training_v3_split_v3features_smoke.csv"
)


def _synthetic_df(n=2000):
    return pl.DataFrame({
        "run": np.full(n, 20000, dtype=np.int64),
        "subrun": np.arange(n, dtype=np.int64) % 50,
        "cycle": np.zeros(n, dtype=np.int64),
        "evt": np.arange(n, dtype=np.int64),
        "sample": (np.arange(n) % 3) + 1,
    })


class TestHashSplit(unittest.TestCase):
    def test_matches_baked_split_column_exactly(self):
        if not os.path.exists(SMOKE_FHC):
            self.skipTest("smoke CSV not present")
        df = pl.read_csv(SMOKE_FHC, columns=["run", "subrun", "cycle", "evt", "split"])
        got = assign_hash_split(df, {"seed": 20261029, "test": 0.20, "valid_start": 0.20, "valid": 0.04})
        baked = df["split"].to_numpy()
        self.assertTrue(np.array_equal(got, baked), f"mismatches: {int((got != baked).sum())}")

    def test_86_4_10_nests_test_and_preserves_valid(self):
        df = _synthetic_df(10000)
        s20 = assign_hash_split(df, {"seed": 20261029, "test": 0.20, "valid_start": 0.20, "valid": 0.04})
        s10 = assign_hash_split(df, {"seed": 20261029, "test": 0.10, "valid_start": 0.20, "valid": 0.04})

        # Identical validation set
        self.assertTrue(np.array_equal(s10 == "valid", s20 == "valid"))
        # Strictly nested test set
        self.assertTrue(np.all((s10 == "test") <= (s20 == "test")))
        self.assertGreater(int((s10 == "test").sum()), 0)
        self.assertLess(int((s10 == "test").sum()), int((s20 == "test").sum()))
        # Released test rows go straight to train
        released = (s20 == "test") & (s10 != "test")
        self.assertTrue(np.all(s10[released] == "train"))
        self.assertTrue(np.array_equal(s10 == "train", (s20 == "train") | released))

    def test_validation_errors(self):
        df = _synthetic_df(10)
        with self.assertRaisesRegex(ValueError, "missing required keys"):
            assign_hash_split(df, {"seed": 1, "test": 0.1})
        with self.assertRaisesRegex(ValueError, "0 < test <= valid_start"):
            assign_hash_split(df, {"seed": 1, "test": 0.25, "valid_start": 0.20, "valid": 0.04})
        with self.assertRaisesRegex(ValueError, "valid > 0"):
            assign_hash_split(df, {"seed": 1, "test": 0.10, "valid_start": 0.20, "valid": 0.0})
        with self.assertRaisesRegex(ValueError, r"valid_start \+ valid < 1"):
            assign_hash_split(df, {"seed": 1, "test": 0.10, "valid_start": 0.90, "valid": 0.15})

    def test_split_column_and_hash_split_mutually_exclusive(self):
        cfg = {
            "dataframe_type": "polars",
            "split_column": "split",
            "hash_split": {"seed": 20261029, "test": 0.10, "valid_start": 0.20, "valid": 0.04},
        }
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            get_train_valid_test_dataloader(cfg)

    def test_pcnumu_data_helper_matches_hash_split(self):
        if not os.path.exists(SMOKE_FHC):
            self.skipTest("smoke CSV not present")
        hs = {"seed": 20261029, "test": 0.10, "valid_start": 0.20, "valid": 0.04}
        cfg = {"data_path": SMOKE_FHC, "split_column": None, "hash_split": hs}
        test_df = pcnumu_data._load_split_rows(SMOKE_FHC, cfg, "test", ["run", "subrun", "cycle", "evt"])
        n_rows, n_uniq, _ = pcnumu_data.scan_test_ids(SMOKE_FHC, None, hash_split=hs)
        self.assertEqual(test_df.height, n_rows)
        self.assertEqual(n_rows, n_uniq)
        n20, _, _ = pcnumu_data.scan_test_ids(SMOKE_FHC, "split")
        self.assertGreater(n_rows, 0.4 * n20)
        self.assertLess(n_rows, 0.6 * n20)


if __name__ == "__main__":
    unittest.main()
