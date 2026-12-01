#!/usr/bin/env python
"""Task 1: Natural-spectrum validation loss curves (unweighted and oscillation-weighted), no retraining.

Re-averages existing per-event validation replay arrays (`per_event/*.npz`) for:
  - r11_sampler-B2n (25 ep)
  - r11_sampler-A (50 ep)
  - r11_sampler-A-flat8 (50 ep)
  - r11_sampler-Ccap10 (50 ep)
  - r11_r08-50ep (50 ep)
and records metadata for r08_per-sample-flat (job 132, pre-149, early-stopped at ep 21, no unweighted log).

Also checks:
  1. Exact agreement between re-averaged unweighted valid loss and train.log valid_full `unweighted`.
  2. Whether each curve has a trough or is still falling at the last epoch (both unweighted and osc-weighted).
  3. Whether the validation split is a random slice of the natural simulation (manifest + KS/bin checks).
  4. Whether optimizer state or an untrained (pre-epoch-0) checkpoint is saved.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import data, epochs as ep_mod, oscillation as osc, report, style  # noqa: E402

SAMPLER_NPZ_DIR = "/data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves/per_event"
R08_50EP_NPZ = "/data/nova/chow/pcnumu-analysis/studies/20261130_alpha-vs-sampler-weights/results/per_event/r08-50ep.npz"
RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
MANIFEST = "/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived/dataset_transformer_ee_fd_fhc_nonswap_training_v3_split_v3features.manifest.json"

RUNS = [
    ("r11_sampler-B2n", f"{RUNS_ROOT}/r11/r11_sampler-B2n/fhc", f"{SAMPLER_NPZ_DIR}/B2n.npz"),
    ("r11_sampler-A", f"{RUNS_ROOT}/r11/r11_sampler-A/fhc", f"{SAMPLER_NPZ_DIR}/A.npz"),
    ("r11_sampler-A-flat8", f"{RUNS_ROOT}/r11/r11_sampler-A-flat8/fhc", f"{SAMPLER_NPZ_DIR}/A-flat8.npz"),
    ("r11_sampler-Ccap10", f"{RUNS_ROOT}/r11/r11_sampler-Ccap10/fhc", f"{SAMPLER_NPZ_DIR}/Ccap10.npz"),
    ("r11_r08-50ep", f"{RUNS_ROOT}/r11/r11_r08-50ep/fhc", R08_50EP_NPZ),
]


def wmean_se(losses, w):
    """Weighted mean and statistical SE (independent events) per epoch; losses shape (E, N)."""
    sw = float(w.sum())
    w2 = w ** 2
    L = (losses @ w) / sw
    se = np.sqrt(((losses - L[:, None]) ** 2) @ w2) / sw
    ess = (sw ** 2) / float(w2.sum())
    return L, se, ess


def paired_diff_se(l_a, l_b, w):
    """Paired difference (l_b - l_a) weighted mean and SE on the same events."""
    d = l_b - l_a
    sw = float(w.sum())
    mean_d = float((d * w).sum() / sw)
    se_d = float(np.sqrt(((w ** 2) * ((d - mean_d) ** 2)).sum()) / sw)
    return mean_d, se_d


def consecutive_rise_trough(loss, k_rise):
    """Josh-style trough rule: first epoch e* (minimum so far) followed by k_rise consecutive epochs
    strictly above loss[e*] (or strictly increasing? We report both definitions explicitly).
    Here: `above_min`: first epoch t where loss[t-k_rise] == min(loss[:t+1]) and all of
    loss[t-k_rise+1 .. t] > loss[t-k_rise]; i.e., no new minimum for k_rise epochs after a minimum.
    """
    best_e = 0
    best_v = loss[0]
    for e in range(1, len(loss)):
        if loss[e] < best_v:
            best_v = loss[e]
            best_e = e
        elif e - best_e >= k_rise:
            return best_e, e
    return None, None


def strictly_rising_after_min(loss, k_rise):
    """Stricter reading of 'trough after a k-epoch rise': first epoch t where loss[t-k] < loss[t-k+1] < ... < loss[t],
    returning the minimum epoch up to t-k."""
    for t in range(k_rise, len(loss)):
        seg = loss[t - k_rise:t + 1]
        if all(seg[i + 1] > seg[i] for i in range(k_rise)):
            best_e = int(np.argmin(loss[:t - k_rise + 1]))
            return best_e, t
    return None, None


def diagnose_curve(L, losses_2d, w):
    """Summarize trough vs still-falling behavior for a validation curve L (length E)."""
    E = len(L)
    raw_min_e = int(np.argmin(L))
    sm_e, sm_val = ep_mod.smoothed(list(L), window=5)
    # 5-epoch centred moving average array over valid centres 2..E-3
    sm_centres = list(range(2, E - 2))
    sm_vals = np.array([L[c - 2:c + 3].mean() for c in sm_centres])
    # Slopes over last 5 and last 10 epochs
    slope_last5 = float(np.polyfit(np.arange(5), L[-5:], 1)[0])
    slope_last10 = float(np.polyfit(np.arange(min(10, E)), L[-min(10, E):], 1)[0])
    # Paired diff raw_min -> last
    diff_min_last, se_min_last = paired_diff_se(losses_2d[raw_min_e], losses_2d[-1], w)
    z_min_last = diff_min_last / se_min_last if se_min_last > 0 else 0.0
    # Paired diff smoothed_min -> last_smoothed_centre (E-3)
    diff_sm_end, se_sm_end = paired_diff_se(losses_2d[sm_e], losses_2d[-1], w)
    # Trough checks
    no_imp_5 = consecutive_rise_trough(L, 5)
    no_imp_7 = consecutive_rise_trough(L, 7)
    strict_5 = strictly_rising_after_min(L, 5)
    strict_7 = strictly_rising_after_min(L, 7)
    # Classify: is it still falling at the end, plateaued, or rising (trough)?
    at_last_sm = (sm_e == E - 3)
    at_last_raw = (raw_min_e >= E - 2)
    if at_last_sm and slope_last5 < 0:
        status = "still_falling"
    elif at_last_sm and slope_last5 >= 0:
        status = "near_end_flat"
    elif z_min_last > 2.0 and (E - 1 - raw_min_e) >= 5:
        status = "clear_trough"
    else:
        status = "shallow_trough_or_flat"
    return dict(
        n_epochs=E,
        ep0=float(L[0]),
        raw_min_epoch=raw_min_e,
        raw_min_loss=float(L[raw_min_e]),
        last_epoch=E - 1,
        last_loss=float(L[-1]),
        diff_min_to_last=diff_min_last,
        se_min_to_last=se_min_last,
        z_min_to_last=z_min_last,
        smoothed5_epoch=sm_e,
        smoothed5_val=float(sm_val),
        smoothed5_last_centre=E - 3,
        smoothed5_at_last_centre=at_last_sm,
        smoothed5_last_val=float(sm_vals[-1]),
        diff_sm_to_last_raw=diff_sm_end,
        se_sm_to_last_raw=se_sm_end,
        slope_last5_per_ep=slope_last5,
        slope_last10_per_ep=slope_last10,
        patience5_pick=no_imp_5[0],
        patience5_trigger=no_imp_5[1],
        patience7_pick=no_imp_7[0],
        patience7_trigger=no_imp_7[1],
        strict_rise5_pick=strict_5[0],
        strict_rise5_trigger=strict_5[1],
        strict_rise7_pick=strict_7[0],
        strict_rise7_trigger=strict_7[1],
        status=status,
    )


def check_valid_split(npz_path):
    """Verify valid split is a random slice of natural MC (manifest + train vs valid spectrum comparison)."""
    man = json.load(open(MANIFEST))
    z = np.load(npz_path)
    yt, st = z["train_trueE"], z["train_sample"]
    yv, sv = z["valid_trueE"], z["valid_sample"]
    ks_all = stats.ks_2samp(yt, yv)
    bins = [0.0, 1.0, 1.5, 3.0, 5.0, 8.0, np.inf]
    bin_names = ["<1", "1-1.5", "1.5-3", "3-5", "5-8", ">=8"]
    per_sample = {}
    for s in (1, 2, 3):
        ks_s = stats.ks_2samp(yt[st == s], yv[sv == s])
        ct, _ = np.histogram(yt[st == s], bins=bins)
        cv, _ = np.histogram(yv[sv == s], bins=bins)
        ft, fv = ct / ct.sum(), cv / cv.sum()
        per_sample[f"S{s}"] = dict(
            n_train=int((st == s).sum()),
            n_valid=int((sv == s).sum()),
            valid_frac_of_tv=float((sv == s).sum() / ((st == s).sum() + (sv == s).sum())),
            ks_stat=float(ks_s.statistic),
            ks_pvalue=float(ks_s.pvalue),
            bin_shares_train={b: float(f) for b, f in zip(bin_names, ft)},
            bin_shares_valid={b: float(f) for b, f in zip(bin_names, fv)},
        )
    return dict(
        manifest_split_rule=man["split_rule"],
        manifest_fractions=man["fractions"],
        manifest_achieved_fractions=man["achieved_fractions"],
        manifest_dropped_nonfinite_n=man["dropped_nonfinite"]["n"],
        ks_all_stat=float(ks_all.statistic),
        ks_all_pvalue=float(ks_all.pvalue),
        per_sample=per_sample,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=False)

    split_check = check_valid_split(RUNS[0][2])

    # Compute oscillation weights once (all runs share exact same valid_trueE; verified below)
    z0 = np.load(RUNS[0][2])
    ref_yv = z0["valid_trueE"]
    w_unw = np.ones_like(ref_yv, dtype=np.float64)
    w_osc = osc.p_mumu(ref_yv, osc.ASIMOV_Z, antineutrino=False, matter=True)

    results = {}
    csv_rows = []
    curves_for_plot = {}

    for name, rd, npz_path in RUNS:
        z = np.load(npz_path)
        assert np.array_equal(z["valid_trueE"], ref_yv), f"{name}: valid_trueE differs"
        valid_l = z["valid"].astype(np.float64)  # (E, N_valid)
        E = valid_l.shape[0]
        # Cross-check against train.log valid_full
        log_rows, _, done = ep_mod.parse_log(os.path.join(rd, "train.log"))
        assert done and len(log_rows) == E, f"{name}: log mismatch"
        logged_unw = np.array([r[3] for r in log_rows], dtype=np.float64)
        logged_ck = np.array([r[1] for r in log_rows], dtype=np.float64)

        L_unw, se_unw, ess_unw = wmean_se(valid_l, w_unw)
        L_osc, se_osc, ess_osc = wmean_se(valid_l, w_osc)

        max_rel_unw = float(np.max(np.abs(L_unw - logged_unw) / np.maximum(np.abs(logged_unw), 1e-12)))
        assert max_rel_unw < 1e-5, f"{name}: unweighted mismatch vs train.log ({max_rel_unw})"

        diag_unw = diagnose_curve(L_unw, valid_l, w_unw)
        diag_osc = diagnose_curve(L_osc, valid_l, w_osc)

        picks_json = json.load(open(os.path.join(rd, "picks", "picks.json")))
        results[name] = dict(
            epochs=E,
            max_rel_diff_vs_logged_unweighted=max_rel_unw,
            ess_unweighted=ess_unw,
            ess_osc=ess_osc,
            existing_picks={k: v["epoch"] for k, v in picks_json["picks"].items()},
            unweighted=diag_unw,
            osc_weighted=diag_osc,
        )
        curves_for_plot[name] = dict(
            ep=np.arange(E), L_unw=L_unw, se_unw=se_unw, L_osc=L_osc, se_osc=se_osc,
            L_ck=logged_ck, diag_unw=diag_unw, diag_osc=diag_osc
        )
        for e in range(E):
            csv_rows.append(dict(
                run=name, epoch=e,
                valid_unweighted=L_unw[e], valid_unweighted_se=se_unw[e],
                logged_unweighted=logged_unw[e],
                valid_osc=L_osc[e], valid_osc_se=se_osc[e],
                logged_checkpoint=logged_ck[e],
            ))

    # Write CSV
    with open(os.path.join(out, "natural_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Plot 2-panel comparison: unweighted (left) and oscillation-weighted (right)
    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=False)
    labels = {
        "r11_sampler-B2n": "B2n (25 ep)",
        "r11_sampler-A": "A (50 ep)",
        "r11_sampler-A-flat8": "A-flat8 (50 ep)",
        "r11_sampler-Ccap10": "Ccap10 (50 ep)",
        "r11_r08-50ep": "r08-50ep (50 ep)",
    }
    for ax, (key, title) in zip(axes, [("unw", "Unweighted natural validation (w = 1)"),
                                       ("osc", "Oscillation-weighted natural validation (Asimov Z P_mumu)")]):
        for i, (name, _, _) in enumerate(RUNS):
            c = curves_for_plot[name]
            col = style.SERIES[i]["color"]
            L = c[f"L_{key}"]
            se = c[f"se_{key}"]
            diag = c[f"diag_{key}"]
            ax.fill_between(c["ep"], L - se, L + se, color=col, alpha=0.18, lw=0)
            ax.plot(c["ep"], L, color=col, lw=1.8, label=f"{labels[name]} (sm5={diag['smoothed5_epoch']}, raw={diag['raw_min_epoch']})")
            ax.plot([diag["smoothed5_epoch"]], [L[diag["smoothed5_epoch"]]], marker="*", ms=10,
                    color=col, mec=style.INK, mew=0.8, zorder=5)
        style.labels(ax, "Epoch", "Validation loss (0.5 MAPE trueE + 0.5 MAPE trueLepE)")
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlim(-0.5, 50.5)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)
    fig.suptitle("FHC natural-spectrum validation loss curves (stars = 5-epoch smoothed min)", fontsize=12)
    fig.tight_layout()
    style.save(fig, out, "natural_valid_curves",
               caption="Fixed-checkpoint natural-spectrum validation loss for r11_sampler-B2n, -A, -A-flat8, -Ccap10, and r11_r08-50ep. Left: unweighted (w=1, ESS=114,114). Right: oscillation-weighted (Asimov Z P(nu_mu->nu_mu), ESS~91,000). Shaded bands = +/- 1 statistical SE. Stars mark the 5-epoch centred moving average minimum.")

    # Also plot B2n zoom (matched vs unweighted vs osc-weighted on dual axes)
    fig2, ax1 = style.figure(size=(7.5, 4.8))
    cb = curves_for_plot["r11_sampler-B2n"]
    ax1.plot(cb["ep"], cb["L_unw"], color=style.SERIES[0]["color"], lw=2.0, marker="o", ms=3.5,
             label=f"Unweighted natural (min={cb['diag_unw']['raw_min_epoch']}, sm5={cb['diag_unw']['smoothed5_epoch']})")
    ax1.plot(cb["ep"], cb["L_osc"], color=style.SERIES[1]["color"], lw=2.0, marker="s", ms=3.5,
             label=f"Osc-weighted natural (min={cb['diag_osc']['raw_min_epoch']}, sm5={cb['diag_osc']['smoothed5_epoch']})")
    ax1.plot(cb["ep"], cb["L_ck"], color=style.SERIES[2]["color"], lw=2.0, ls="--", marker="^", ms=3.5,
             label="B2n draw-rate-weighted (min=4, sm5=8)")
    style.labels(ax1, "Epoch", "Validation loss")
    ax1.set_xlim(-0.5, 24.5)
    style.tag(ax1, "FHC · r11_sampler-B2n", loc="upper right")
    ax1.legend(loc="center right", fontsize=9, frameon=True, framealpha=0.9)
    fig2.tight_layout()
    style.save(fig2, out, "b2n_natural_vs_matched",
               caption="r11_sampler-B2n (FHC) validation loss under B2n draw-rate weights (dashed) vs unweighted natural (w=1) and oscillation-weighted natural (Asimov Z P_mumu).")

    summary = dict(
        split_check=split_check,
        oscillation=osc.describe(osc.ASIMOV_Z, antineutrino=False),
        r08_pre149_note="r08_per-sample-flat/fhc (job 132) predates job 149: no valid_full unweighted log, early-stopped at epoch 21 (best=17), only epochs 17-21 kept. r11_r08-50ep is the exact same config run for 50 fixed epochs with all checkpoints and valid_full logged.",
        resume_note="Not cleanly resumable: trainer saves only model.state_dict() (no AdamW optimizer moments or RNG/sampler state). Epoch 0 is after 1 full epoch of training; no untrained checkpoint is saved.",
        runs=results,
    )
    report.write_json(os.path.join(out, "summary.json"), summary)

    # Print concise table to stdout
    print("\n=== SPLIT CHECK ===")
    print(f"Split rule: {split_check['manifest_split_rule']}")
    print(f"KS train vs valid (all): stat={split_check['ks_all_stat']:.5f}, p={split_check['ks_all_pvalue']:.4f}")
    for s, d in split_check["per_sample"].items():
        print(f"  {s}: valid={d['n_valid']} ({100*d['valid_frac_of_tv']:.3f}% of T+V), KS p={d['ks_pvalue']:.4f}")

    for wname in ("unweighted", "osc_weighted"):
        print(f"\n=== {wname.upper()} (ESS={results['r11_sampler-B2n']['ess_unweighted' if wname=='unweighted' else 'ess_osc']:.0f}) ===")
        print(f"{'run':20s} {'E':>2s} {'raw_min':>7s} {'sm5':>4s} {'last_c':>6s} {'L(min)':>8s} {'L(last)':>8s} {'rise±SE (z)':>18s} {'slope5':>10s} {'pat5':>5s} {'pat7':>5s} {'status'}")
        for name, _, _ in RUNS:
            d = results[name][wname]
            print(f"{name:20s} {d['n_epochs']:2d} {d['raw_min_epoch']:7d} {d['smoothed5_epoch']:4d} {d['smoothed5_last_centre']:6d} "
                  f"{d['raw_min_loss']:8.5f} {d['last_loss']:8.5f} "
                  f"{d['diff_min_to_last']:+.5f}±{d['se_min_to_last']:.5f}({d['z_min_to_last']:+.1f}) "
                  f"{d['slope_last5_per_ep']:+.6f} {str(d['patience5_pick']):>5s} {str(d['patience7_pick']):>5s} {d['status']}")


if __name__ == "__main__":
    main()
