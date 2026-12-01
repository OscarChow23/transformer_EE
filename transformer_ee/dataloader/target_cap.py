"""Supervised energy labels for capped training and validation splits."""
import math

import numpy as np


def validate_target_cap(cfg):
    cap = cfg["target_cap"]
    if cfg.get("dataframe_type", "pandas") != "polars":
        raise ValueError("target_cap requires dataframe_type 'polars'")
    if not {"trueE", "trueLepE"}.issubset(cfg["target"]):
        raise ValueError("target_cap requires both trueE and trueLepE targets")
    mode = cap.get("mode") if isinstance(cap, dict) else None
    keys = {"step": ("threshold", "value"), "clamp": ("max",)}.get(mode) if isinstance(mode, str) else None
    if keys is None or set(cap) != {"mode", *keys}:
        raise ValueError("target_cap requires step with threshold/value, or clamp with max")
    for key in keys:
        v = cap[key]
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"target_cap {key} must be finite and positive")
    if mode == "step" and cap["value"] < cap["threshold"]:
        raise ValueError("target_cap step value must be at least its threshold")


def capped_energy(values, cap):
    """Transform original-precision energies before casting labels to training dtype."""
    if cap["mode"] == "step":
        return np.where(values > cap["threshold"], cap["value"], values)
    return np.minimum(values, cap["max"])
