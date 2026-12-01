#!/usr/bin/env python
"""Weighted counterparts of the Task 1 and Task 3 plots (using existing per-event replay files, no inference):
  1. b2n_weighted_train_vs_valid_by_sample_energy.png:
     Same 3x6 (sample, trueE bin) grid as Task 3, but weighted by B2n expected draw rates (as in B2n's logged
     matched validation loss), annotated with each bin's B2n validation weight share, ESS, and contribution to
     the overall ep 4 -> ep 24 rise.
  2. matched_weighted_valid_curves.png:
     Same 5-run layout as Task 1's natural_valid_curves.png, but showing each run's own logged matched/checkpoint
     weighted validation loss (with stars at its old matched smoothed-5 pick).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import style  # noqa: E402

B2N_NPZ = "/data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves/per_event/B2n.npz"
TASK1_CSV = "/data/nova/chow/pcnumu-analysis/studies/20261201_b2n-natural-selection/task1_natural_curves/natural_curves.csv"

BINS = [
    ("<1", 0.0, 1.0),
    ("1-1.5", 1.0, 1.5),
    ("1.5-3", 1.5, 3.0),
    ("3-5", 3.0, 5.0),
    ("5-8", 5.0, 8.0),
    (">=8", 8.0, np.inf),
]


def wmean_se(losses_2d, w):
    sw = float(w.sum())
    w2 = w * w
    L = (losses_2d @ w) / sw
    se = np.sqrt(((losses_2d - L[:, None]) ** 2) @ w2) / sw
    ess = (sw * sw) / float(w2.sum())
    return L, se, ess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415

    # --- Plot 1: B2n-weighted 3x6 grid ---
    zb = np.load(B2N_NPZ)
    tr_l = zb["train"].astype(np.float64)
    va_l = zb["valid"].astype(np.float64)
    tr_E, tr_s, tr_r = zb["train_trueE"], zb["train_sample"], zb["train_rate"]
    va_E, va_s, va_r = zb["valid_trueE"], zb["valid_sample"], zb["valid_rate"]
    ep = np.arange(tr_l.shape[0])
    tot_va_w = float(va_r.sum())

    fig, axes = plt.subplots(3, 6, figsize=(18.5, 9.4), sharex=True)
    contrib_lines = []
    for r_idx, s in enumerate((1, 2, 3)):
        for c_idx, (bname, lo, hi) in enumerate(BINS):
            ax = axes[r_idx, c_idx]
            mt = (tr_s == s) & (tr_E >= lo) & (tr_E < hi)
            mv = (va_s == s) & (va_E >= lo) & (va_E < hi)
            Lt, se_t, _ = wmean_se(tr_l[:, mt], tr_r[mt])
            Lv, se_v, ess_v = wmean_se(va_l[:, mv], va_r[mv])
            share = float(va_r[mv].sum() / tot_va_w)
            contrib_4_24 = share * float(Lv[24] - Lv[4])
            contrib_lines.append((s, bname, share, ess_v, float(Lv[4]), float(Lv[24]), contrib_4_24))

            ax.fill_between(ep, Lt - se_t, Lt + se_t, color=style.SERIES[1]["color"], alpha=0.22, lw=0)
            ax.plot(ep, Lt, color=style.SERIES[1]["color"], lw=1.6, label="Frozen train (B2n-w)")
            ax.fill_between(ep, Lv - se_v, Lv + se_v, color=style.SERIES[2]["color"], alpha=0.22, lw=0)
            ax.plot(ep, Lv, color=style.SERIES[2]["color"], lw=1.6, label="Valid (B2n-w)")
            if r_idx == 0:
                ax.set_title(f"{bname} GeV", fontsize=10.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"Sample {s}\nB2n-weighted loss", fontsize=9.5)
            if r_idx == 2:
                ax.set_xlabel("Epoch", fontsize=9.5)
            ax.text(0.03, 0.96,
                    f"w-share={100*share:.1f}%, ESS={ess_v:.0f}\nΔ(4→24)={Lv[24]-Lv[4]:+.4f}\ncontrib={contrib_4_24:+.5f}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
            ax.set_xlim(-0.5, 24.5)
            # Highlight the biggest positive-rise contributors
            if contrib_4_24 > 0.002:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#c0392b")
                    sp.set_linewidth(1.8)
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle("r11_sampler-B2n (FHC): B2n-WEIGHTED frozen train vs validation loss by (sample, trueE bin)\n"
                 "(red border = bins contributing > +0.002 to the overall ep 4→24 rise of +0.00665)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    style.save(fig, out, "b2n_weighted_train_vs_valid_by_sample_energy",
               caption="B2n-weighted counterpart of b2n_train_vs_valid_by_sample_energy.png: each bin uses B2n expected draw-rate weights on frozen train (blue) and valid (red). Annotations show the bin's share of total B2n validation weight, its Kish ESS, its ep 4->24 change, and its additive contribution (share x change) to the overall ep 4->24 rise (+0.00665).")

    # --- Plot 2: 5-run own-weighted (matched/checkpoint) validation curves ---
    df = pd.read_csv(TASK1_CSV)
    fig2, ax2 = style.figure(size=(8.2, 5.2))
    labels = {
        "r11_sampler-B2n": ("B2n (25 ep, own B2n weights)", 8, 4),
        "r11_sampler-A": ("A (50 ep, own A weights)", 4, 5),
        "r11_sampler-A-flat8": ("A-flat8 (50 ep, own A-flat8 weights)", 4, 5),
        "r11_sampler-Ccap10": ("Ccap10 (50 ep, own Ccap10 weights)", 16, 17),
        "r11_r08-50ep": ("r08-50ep (50 ep, own r08 weights)", 46, 48),
    }
    for i, (run, (lbl, sm_e, raw_e)) in enumerate(labels.items()):
        g = df[df["run"] == run]
        col = style.SERIES[i]["color"]
        ep_r = g["epoch"].to_numpy()
        L_ck = g["logged_checkpoint"].to_numpy()
        ax2.plot(ep_r, L_ck, color=col, lw=1.8, label=f"{lbl} [sm5={sm_e}, raw={raw_e}]")
        ax2.plot([sm_e], [L_ck[sm_e]], marker="*", ms=11, color=col, mec=style.INK, mew=0.8, zorder=5)
    style.labels(ax2, "Epoch", "Own matched / checkpoint weighted validation loss")
    ax2.set_title("Previous view: each run under its own weighted validation loss\n"
                  "(note: different weights per curve — compare shapes/troughs, not vertical heights)", fontsize=10.5, pad=8)
    ax2.set_xlim(-0.5, 50.5)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)
    fig2.tight_layout()
    style.save(fig2, out, "matched_weighted_valid_curves",
               caption="Counterpart to natural_valid_curves.png showing each run's own logged matched/checkpoint weighted validation loss. Stars mark the old 5-epoch smoothed picks (B2n=8, A=4, A-flat8=4, Ccap10=16, r08-50ep=46).")

    print("Top contributors to B2n ep 4 -> ep 24 weighted rise (sum =", f"{sum(x[6] for x in contrib_lines):+.5f}):")
    for s, bname, share, ess_v, l4, l24, c in sorted(contrib_lines, key=lambda x: x[6], reverse=True)[:6]:
        print(f"  S{s} {bname:5s}: share={100*share:5.1f}%, ESS={ess_v:7.1f}, L4={l4:.4f} -> L24={l24:.4f} (Δ={l24-l4:+.4f}), contrib={c:+.5f}")


if __name__ == "__main__":
    main()
