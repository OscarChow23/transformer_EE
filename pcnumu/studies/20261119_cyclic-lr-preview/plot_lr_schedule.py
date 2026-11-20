"""Preview of the proposed cyclic learning-rate schedules (plan: pcnumu-analysis/plans/cyclic-lr-20261119).

No training involved: plots the LR as a function of epoch for the constant control, the proposed
log-scale cyclic cosine, its step-2 variant, and the linear cycle written after the 19 Nov meeting.

Usage: python -m pcnumu.studies.20261119_cyclic-lr-preview.plot_lr_schedule   (or run the file directly)
"""
import os
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import style  # noqa: E402

OUT = "/data/nova/chow/pcnumu-analysis/plans/cyclic-lr-20261119/figures"
LR_C, EPOCHS = 1e-4, 50


def log_cycle(t, a, period, peak):
    return LR_C * 10.0 ** (a * np.cos(2 * np.pi * (t - peak) / period))


def lin_cycle(t, amp, period, peak):
    return LR_C * (1.0 + amp * np.cos(2 * np.pi * (t - peak) / period))


def main():
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    t = np.linspace(0, EPOCHS, EPOCHS * 200 + 1)  # 200 points per epoch; training steps ~1,063 per epoch
    curves = [
        ("Constant 1e-4 (control)", np.full_like(t, LR_C)),
        (r"Proposed: $a{=}0.7$, $P{=}10$", log_cycle(t, 0.7, 10, 5)),
        (r"Step 2: $a{=}1.0$, $P{=}10$", log_cycle(t, 1.0, 10, 5)),
        ("19 Nov linear cycle", lin_cycle(t, 0.9, 20, 5)),
    ]
    style.use()
    fig, ax = style.figure(size=(8.0, 5.4))
    for k, (label, lr) in enumerate(curves):
        s = style.SERIES[k]
        ax.plot(t, lr, color=s["color"], ls=s["ls"], lw=2 if k == 1 else 1.4, label=label)
    troughs = np.arange(0, EPOCHS + 1, 10)
    s = style.SERIES[1]
    ax.plot(troughs, log_cycle(troughs, 0.7, 10, 5), ls="none", marker=s["marker"], color=s["color"],
            markersize=7, clip_on=False, zorder=5, label="Proposed: low points (settle)")
    ax.set_yscale("log")
    ax.set_xlim(0, EPOCHS)
    ax.set_ylim(6e-6, 2e-3)
    ax.set_xticks(range(0, EPOCHS + 1, 5))
    style.labels(ax, "Epoch", "Learning rate")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9, ncol=3, frameon=False)
    style.tag(ax, "AdamW, LR updated every batch")
    caption = (
        "Learning rate vs epoch (log y) for the proposed first cyclic-LR trial, 50-epoch fixed budget. "
        "Black: constant 1e-4 control. Blue: proposed LR = 1e-4 * 10^(0.7 cos(2 pi (t-5)/10)), "
        "2e-5 to 5e-4, centred (geometric mean) on 1e-4, starting and ending at a low point; squares mark the "
        "low points at epochs 0,10,...,50. Red: step-2 variant with a = 1.0 (1e-5 to 1e-3). Green: linear cycle "
        "1e-4 + 9e-5 cos(2 pi (t-5)/20) written after the 19 Nov meeting (1e-5 to 1.9e-4, ends at 1e-4). "
        "Curves are analytic; no training. Plan: pcnumu-analysis/plans/cyclic-lr-20261119/plan.md."
    )
    style.save(fig, OUT, "lr_schedule_preview", caption=caption)
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    with open(os.path.join(OUT, "provenance.txt"), "w") as f:
        f.write(f"script: {os.path.abspath(__file__)}\ncommit: {commit} dirty={dirty}\n"
                f"command: {' '.join([sys.executable] + sys.argv)}\ninputs: none (analytic curves)\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
