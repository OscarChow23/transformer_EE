"""Deterministic per-event uniform numbers, used to assign and subsample dataset splits.

An event's (run, subrun, cycle, evt) is packed into one 64-bit key and mixed with SplitMix64, so the
same event always gets the same number for a given seed, independent of file order.
"""
import numpy as np


def splitmix64(x):
    """SplitMix64 finaliser on a uint64 array (wraps modulo 2^64)."""
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def packed_event_key(run, subrun, cycle, evt):
    """One uint64 per event: ((run * 1000 + subrun) * 1000 + cycle) * 10^6 + evt."""
    return ((run * np.uint64(1000) + subrun) * np.uint64(1000) + cycle) * np.uint64(10**6) + evt


def event_uniform(run, subrun, cycle, evt, seed):
    """A number in [0, 1) per event, from its packed key and the seed."""
    key = packed_event_key(run, subrun, cycle, evt)
    with np.errstate(over="ignore"):
        return splitmix64(key ^ np.uint64(seed)).astype(np.float64) / 2.0**64


def assign_hash_split(df, hash_split):
    """Deterministic per-event 'train'/'valid'/'test' labels from (run, subrun, cycle, evt).

    Config keys:
      seed (int): SplitMix64 seed (e.g. 20261029, matching make_split_csv.py).
      test (float): fraction in [0, test) assigned to 'test'.
      valid (float): fraction in [valid_start, valid_start + valid) assigned to 'valid'.
      valid_start (float, optional): start of the 'valid' interval; defaults to `test`.
        Setting valid_start=0.20, valid=0.04 with test=0.10 keeps the exact same 4% validation
        events as a 76/4/20 split while nesting the 10% test set inside the 20% test set.
    """
    required = ("seed", "test", "valid")
    missing = [k for k in required if k not in hash_split]
    if missing:
        raise ValueError(f"hash_split missing required keys: {missing}")
    seed = int(hash_split["seed"])
    f_test = float(hash_split["test"])
    f_valid = float(hash_split["valid"])
    valid_start = float(hash_split.get("valid_start", f_test))
    if not (0.0 < f_test <= valid_start):
        raise ValueError(f"hash_split requires 0 < test <= valid_start (got test={f_test}, valid_start={valid_start})")
    if not (f_valid > 0.0 and valid_start + f_valid < 1.0):
        raise ValueError(f"hash_split requires valid > 0 and valid_start + valid < 1 (got {valid_start} + {f_valid})")

    import polars as pl  # pylint: disable=C0415

    id_cols = ("run", "subrun", "cycle", "evt")
    run, sub, cyc, evt = (df[c].cast(pl.UInt64).to_numpy() for c in id_cols)
    if run.size:
        if sub.max() >= 1000 or cyc.max() >= 1000 or evt.max() >= 10**6 or run.max() >= 10**7:
            raise ValueError("ID out of range for packed event key; widen packing")
    u = event_uniform(run, sub, cyc, evt, seed)
    is_test = u < f_test
    is_valid = (u >= valid_start) & (u < valid_start + f_valid)
    return np.where(is_test, "test", np.where(is_valid, "valid", "train"))
