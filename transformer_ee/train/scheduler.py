"""Optional cyclic learning rate, stepped after every optimizer update.

    "lr_scheduler": {"form": "log" | "linear", "amplitude": a, "period_epochs": P, "peak_epoch": t0}

With t in epochs (updates / batches per epoch), c = cos(2 pi (t - t0) / P) and lr0 = optimizer.kwargs.lr:
    log:    lr = lr0 * 10 ** (a * c)
    linear: lr = lr0 * (1 + a * c)
"""
import math

from torch.optim.lr_scheduler import LambdaLR


def lr_factor(sc, t):
    c = math.cos(2 * math.pi * (t - sc["peak_epoch"]) / sc["period_epochs"])
    return 10 ** (sc["amplitude"] * c) if sc["form"] == "log" else 1 + sc["amplitude"] * c


def create_scheduler(config, optimizer, steps_per_epoch):
    sc = config.get("lr_scheduler")
    if not sc:
        return None  # constant LR, as before
    max_amplitude = 1 if sc["form"] == "linear" else math.inf  # a linear LR must stay positive
    if sc["form"] not in ("log", "linear") or sc["period_epochs"] <= 0 or not 0 <= sc["amplitude"] < max_amplitude:
        raise ValueError(f"bad lr_scheduler: {sc}")
    return LambdaLR(optimizer, lambda step: lr_factor(sc, step / steps_per_epoch))
