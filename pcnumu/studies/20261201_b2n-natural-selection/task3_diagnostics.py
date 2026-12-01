#!/usr/bin/env python
"""Task 3: Overfitting vs mismatch vs noise diagnostics from existing per-event replay files (no training, no test set).

Computes for r11_sampler-B2n (with r11_r08-50ep and other r11 samplers for ESS / memorisation context):
  1. Per-(sample, true-energy bin) unweighted valid vs frozen train curves across epochs 0..24.
  2. Memorisation signature: gap(e) = L_valid(e) - L_train(e) vs cumulative expected draws per event (e+1)*rate.
  3. Paired bootstrap (B=10,000, same resampled validation events for both epochs) for:
       - L_B2n(ep 24) - L_B2n(ep 4)
       - L_B2n(ep 24) - L_B2n(ep 8)
       - L_B2n(ep 24) - L_B2n(ep 4) restricted to 5-8 GeV
       - L_unw(ep 24) - L_unw(ep 4) (unweighted natural contrast)
  4. Kish ESS = (sum w)^2 / sum(w^2), overall and for 5-8 GeV (overall and by sample), for all r11 samplers + r08-50ep.
  5. Records explicitly that no untrained (pre-epoch-0) checkpoint exists on disk.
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
from pcnumu.core import report, style  # noqa: E402

SAMPLER_NPZ_DIR = "/data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves/per_event"
R08_50EP_NPZ = "/data/nova/chow/pcnumu-analysis/studies/20261130_alpha-vs-sampler-weights/results/per_event/r08-50ep.npz"

BINS = [
    ("<1", 0.0, 1.0),
    ("1-1.5", 1.0, 1.5),
    ("1.5-3", 1.5, 3.0),
    ("3-5", 3.0, 5.0),
    ("5-8", 5.0, 8.0),
    (">=8", 8.0, np.inf),
]


def kish_ess(w):
    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    return (sw * sw / sw2) if sw2 > 0 else 0.0


def paired_bootstrap_ratio(l_a, l_b, w, n_boot=10000, seed=20261201, batch=200):
    """Paired bootstrap of weighted mean(l_b) - weighted mean(l_a) on identical resampled events.
    Because the denominator sum_{i in S*} w_i varies across resamples, uses the exact ratio estimator in each draw.
    """
    n = len(w)
    sw = float(w.sum())
    la_pt = float((w * l_a).sum() / sw)
    lb_pt = float((w * l_b).sum() / sw)
    pt = lb_pt - la_pt
    # Linearized (delta-method) SE of ratio difference: d_i = (l_b,i - lb_pt) - (l_a,i - la_pt)
    u = w * ((l_b - lb_pt) - (l_a - la_pt))
    se_lin = float(np.sqrt(np.sum(u * u)) / sw)

    rng = np.random.default_rng(seed)
    wl_a = w * l_a
    wl_b = w * l_b
    wl_d = wl_b - wl_a
    # Exact ratio difference in resample S*: sum(w*(l_b - l_a)) / sum(w)
    # Wait: (sum w*l_b / sum w) - (sum w*l_a / sum w) == sum(w*(l_b - l_a)) / sum(w)!
    # Exact algebraically because the same resampled events S* appear in both numerators and denominator.
    boots = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        m = min(batch, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        num = wl_d[idx].sum(axis=1)
        den = w[idx].sum(axis=1)
        boots[done:done + m] = num / den
        done += m
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    return dict(
        n_events=int(n),
        n_boot=int(n_boot),
        ess=kish_ess(w),
        L_a=la_pt,
        L_b=lb_pt,
        point_diff=pt,
        se_linearized=se_lin,
        boot_mean=float(boots.mean()),
        boot_se=float(boots.std(ddof=1)),
        ci95_lo=float(ci_lo),
        ci95_hi=float(ci_hi),
        z_boot=float(pt / boots.std(ddof=1)),
        p_le_0=float(np.mean(boots <= 0.0)),
        p_ge_0=float(np.mean(boots >= 0.0)),
    ), boots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=False)

    zb = np.load(f"{SAMPLER_NPZ_DIR}/B2n.npz")
    zr = np.load(R08_50EP_NPZ)

    tr_l = zb["train"].astype(np.float64)   # (25, N_tr)
    va_l = zb["valid"].astype(np.float64)   # (25, N_va)
    tr_E, tr_s, tr_r = zb["train_trueE"], zb["train_sample"], zb["train_rate"]
    va_E, va_s, va_r = zb["valid_trueE"], zb["valid_sample"], zb["valid_rate"]
    E = tr_l.shape[0]
    ep = np.arange(E)

    # Also load r08-50ep for memorisation comparison at ep 24
    r08_tr_l = zr["train"][:25].astype(np.float64)
    r08_va_l = zr["valid"][:25].astype(np.float64)

    # 1. Per (sample, trueE bin) unweighted valid vs frozen train curves
    bin_rows = []
    grid_data = {}
    for s in (1, 2, 3):
        for bname, lo, hi in BINS:
            mt = (tr_s == s) & (tr_E >= lo) & (tr_E < hi)
            mv = (va_s == s) & (va_E >= lo) & (va_E < hi)
            nt, nv = int(mt.sum()), int(mv.sum())
            Lt = tr_l[:, mt].mean(axis=1)
            Lv = va_l[:, mv].mean(axis=1)
            se_t = tr_l[:, mt].std(axis=1, ddof=1) / np.sqrt(nt)
            se_v = va_l[:, mv].std(axis=1, ddof=1) / np.sqrt(nv)
            gap = Lv - Lt
            mean_rate_tr = float(tr_r[mt].mean())
            mean_rate_va = float(va_r[mv].mean())
            # r08-50ep at ep 24 in same bin
            r08_gap24 = float(r08_va_l[24, mv].mean() - r08_tr_l[24, mt].mean())
            grid_data[(s, bname)] = dict(
                nt=nt, nv=nv, Lt=Lt, Lv=Lv, se_t=se_t, se_v=se_v, gap=gap,
                mean_rate_tr=mean_rate_tr, mean_rate_va=mean_rate_va,
                r08_gap24=r08_gap24,
            )
            for e in range(E):
                bin_rows.append(dict(
                    sample=s, bin=bname, epoch=e,
                    n_train=nt, n_valid=nv,
                    mean_rate_train=mean_rate_tr,
                    cum_expected_draws=(e + 1) * mean_rate_tr,
                    train_unw=float(Lt[e]), train_unw_se=float(se_t[e]),
                    valid_unw=float(Lv[e]), valid_unw_se=float(se_v[e]),
                    gap_unw=float(gap[e]),
                ))

    with open(os.path.join(out, "b2n_sample_energy_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bin_rows[0].keys()))
        w.writeheader()
        w.writerows(bin_rows)

    # Plot 1: 3x6 grid of unweighted valid vs frozen train curves
    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = plt.subplots(3, 6, figsize=(18.5, 9.2), sharex=True)
    for r_idx, s in enumerate((1, 2, 3)):
        for c_idx, (bname, _, _) in enumerate(BINS):
            ax = axes[r_idx, c_idx]
            d = grid_data[(s, bname)]
            ax.fill_between(ep, d["Lt"] - d["se_t"], d["Lt"] + d["se_t"], color=style.SERIES[1]["color"], alpha=0.22, lw=0)
            ax.plot(ep, d["Lt"], color=style.SERIES[1]["color"], lw=1.6, label="Frozen train (unw)")
            ax.fill_between(ep, d["Lv"] - d["se_v"], d["Lv"] + d["se_v"], color=style.SERIES[2]["color"], alpha=0.22, lw=0)
            ax.plot(ep, d["Lv"], color=style.SERIES[2]["color"], lw=1.6, label="Valid (unw)")
            if r_idx == 0:
                ax.set_title(f"{bname} GeV", fontsize=10.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"Sample {s}\nUnweighted loss", fontsize=9.5)
            if r_idx == 2:
                ax.set_xlabel("Epoch", fontsize=9.5)
            ax.text(0.03, 0.96,
                    f"N_v={d['nv']:,}, r={d['mean_rate_tr']:.1f}\ngap24={d['gap'][-1]:+.4f}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.78))
            ax.set_xlim(-0.5, 24.5)
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle("r11_sampler-B2n (FHC): Unweighted frozen train vs validation loss by (sample, trueE bin)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    style.save(fig, out, "b2n_train_vs_valid_by_sample_energy",
               caption="r11_sampler-B2n (FHC) unweighted per-event loss on frozen train (blue) and valid (red) splits across epochs 0-24, partitioned by (sample, trueE bin). Annotations show valid event count N_v, mean B2n expected draws/event/epoch r, and final epoch-24 gap (valid - train).")

    # 2. Memorisation signature: gap vs cumulative expected draws per event
    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    bin_colors = {bname: style.SERIES[i % len(style.SERIES)]["color"] for i, (bname, _, _) in enumerate(BINS)}
    sample_ls = {1: "-", 2: "--", 3: ":"}
    sample_mk = {1: "o", 2: "s", 3: "^"}

    cum24_list, gap24_list, r08_gap24_list, label_list = [], [], [], []
    for s in (1, 2, 3):
        for bname, _, _ in BINS:
            d = grid_data[(s, bname)]
            cum = (ep + 1) * d["mean_rate_tr"]
            ax_a.plot(cum, d["gap"], color=bin_colors[bname], ls=sample_ls[s], lw=1.4, alpha=0.85,
                      label=f"S{s} {bname}" if (s in (2, 3) and bname in ("3-5", "5-8", ">=8")) else None)
            ax_b.scatter([cum[-1]], [d["gap"][-1]], color=bin_colors[bname], marker=sample_mk[s], s=55,
                         edgecolor=style.INK, lw=0.6, zorder=4)
            if d["gap"][-1] > 0.025 or cum[-1] > 200:
                ax_b.annotate(f"S{s} {bname}", (cum[-1], d["gap"][-1]), textcoords="offset points",
                              xytext=(5, 3), fontsize=8)
            cum24_list.append(cum[-1])
            gap24_list.append(d["gap"][-1])
            r08_gap24_list.append(d["r08_gap24"])
            label_list.append(f"S{s} {bname}")

    spearman_r, spearman_p = stats.spearmanr(cum24_list, gap24_list)
    pearson_log_r, pearson_log_p = stats.pearsonr(np.log10(cum24_list), gap24_list)

    ax_a.set_xscale("log")
    ax_a.axhline(0, color=style.MUTED, lw=0.8, ls="--")
    style.labels(ax_a, "Cumulative expected draws per event, (epoch+1) × rate", "Unweighted gap (valid − train)")
    ax_a.set_title("Trajectories across epochs 0–24 (all 18 bins)", fontsize=10.5)
    ax_a.legend(loc="upper left", fontsize=8, frameon=True, ncol=2)

    ax_b.set_xscale("log")
    ax_b.axhline(0, color=style.MUTED, lw=0.8, ls="--")
    style.labels(ax_b, "Cumulative expected draws at epoch 24 (25 × rate)", "Epoch-24 unweighted gap (valid − train)")
    ax_b.set_title(f"Epoch 24 across 18 bins (Spearman r={spearman_r:.3f}, p={spearman_p:.2e})", fontsize=10.5)
    # Add legend for samples (marker shapes)
    for s in (1, 2, 3):
        ax_b.scatter([], [], color="grey", marker=sample_mk[s], s=45, label=f"Sample {s}")
    ax_b.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig2.suptitle("r11_sampler-B2n memorisation signature: train–valid gap vs cumulative expected draws", fontsize=12)
    fig2.tight_layout()
    style.save(fig2, out, "b2n_gap_vs_cumulative_draws",
               caption=f"Unweighted train-valid gap per (sample, trueE) bin vs cumulative expected draws per event (epoch+1)*rate in r11_sampler-B2n. Left: full trajectories across epochs 0-24. Right: epoch-24 endpoints across all 18 bins (Spearman r={spearman_r:.3f}, p={spearman_p:.2e}; Pearson vs log10 draws r={pearson_log_r:.3f}).")

    # 3. Paired bootstrap over validation events
    m58 = (va_E >= 5.0) & (va_E < 8.0)
    w_one = np.ones_like(va_r)
    boot_b2n_24_4, arr_24_4 = paired_bootstrap_ratio(va_l[4], va_l[24], va_r, n_boot=a.n_boot, seed=20261201)
    boot_b2n_24_8, _ = paired_bootstrap_ratio(va_l[8], va_l[24], va_r, n_boot=a.n_boot, seed=20261202)
    boot_b2n_8_4, _ = paired_bootstrap_ratio(va_l[4], va_l[8], va_r, n_boot=a.n_boot, seed=20261203)
    boot_b2n_58_24_4, _ = paired_bootstrap_ratio(va_l[4, m58], va_l[24, m58], va_r[m58], n_boot=a.n_boot, seed=20261204)
    boot_unw_24_4, _ = paired_bootstrap_ratio(va_l[4], va_l[24], w_one, n_boot=a.n_boot, seed=20261205)

    # Plot bootstrap histogram for L_B2n(24) - L_B2n(4)
    fig3, ax3 = style.figure(size=(7.4, 4.6))
    ax3.hist(arr_24_4, bins=60, color=style.SERIES[2]["color"], alpha=0.72, edgecolor="white", lw=0.4)
    ax3.axvline(0.0, color=style.INK, ls="--", lw=1.2, label="0 (no rise)")
    ax3.axvline(boot_b2n_24_4["point_diff"], color=style.SERIES[0]["color"], lw=2.0,
                label=f"Point est = {boot_b2n_24_4['point_diff']:+.5f}")
    ax3.axvspan(boot_b2n_24_4["ci95_lo"], boot_b2n_24_4["ci95_hi"], color=style.SERIES[0]["color"], alpha=0.14,
                label=f"95% CI [{boot_b2n_24_4['ci95_lo']:+.5f}, {boot_b2n_24_4['ci95_hi']:+.5f}]")
    style.labels(ax3, "L_B2n(epoch 24) − L_B2n(epoch 4)", "Bootstrap resamples")
    ax3.set_title(f"Paired bootstrap (B={a.n_boot:,}, same validation events): P(Δ ≤ 0) = {boot_b2n_24_4['p_le_0']:.4f}", fontsize=10.5)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig3.tight_layout()
    style.save(fig3, out, "b2n_paired_bootstrap_ep24_vs_ep4",
               caption=f"Paired bootstrap distribution (B={a.n_boot:,} resamples of the 114,114 validation events) of L(epoch 24) - L(epoch 4) under B2n draw-rate weights. Point estimate {boot_b2n_24_4['point_diff']:+.5f}, boot SE {boot_b2n_24_4['boot_se']:.5f}, 95% CI [{boot_b2n_24_4['ci95_lo']:+.5f}, {boot_b2n_24_4['ci95_hi']:+.5f}], P(Delta <= 0) = {boot_b2n_24_4['p_le_0']:.4f}.")

    # 4. Kish ESS table across B2n and all compared runs
    ess_table = {}
    for label, path, wkey in [
        ("r11_sampler-B2n", f"{SAMPLER_NPZ_DIR}/B2n.npz", "valid_rate"),
        ("r11_sampler-A", f"{SAMPLER_NPZ_DIR}/A.npz", "valid_rate"),
        ("r11_sampler-A-flat8", f"{SAMPLER_NPZ_DIR}/A-flat8.npz", "valid_rate"),
        ("r11_sampler-Ccap10", f"{SAMPLER_NPZ_DIR}/Ccap10.npz", "valid_rate"),
        ("r11_r08-50ep", R08_50EP_NPZ, "valid_w08"),
    ]:
        z = np.load(path)
        w = z[wkey].astype(np.float64)
        yv = z["valid_trueE"]
        sv = z["valid_sample"]
        m_58 = (yv >= 5.0) & (yv < 8.0)
        sw_all = float(w.sum())
        per_s_58 = {}
        for s in (1, 2, 3):
            ms = m_58 & (sv == s)
            per_s_58[f"S{s}"] = dict(
                n=int(ms.sum()),
                ess=kish_ess(w[ms]),
                weight_share=float(w[ms].sum() / sw_all),
            )
        ess_table[label] = dict(
            n_all=int(len(w)),
            ess_all=kish_ess(w),
            n_5to8=int(m_58.sum()),
            ess_5to8=kish_ess(w[m_58]),
            weight_share_5to8=float(w[m_58].sum() / sw_all),
            by_sample_5to8=per_s_58,
        )

    summary = dict(
        untrained_checkpoint_note="No untrained (pre-epoch-0) checkpoint exists on disk. MVtrainer saves last_model_epoch_0000.zip after completing epoch 0.",
        memorisation_correlation_ep24=dict(
            n_bins=len(cum24_list),
            spearman_r=float(spearman_r),
            spearman_p=float(spearman_p),
            pearson_log10_r=float(pearson_log_r),
            pearson_log10_p=float(pearson_log_p),
            top_bins=[
                dict(
                    bin=label_list[i],
                    cum_draws_ep24=float(cum24_list[i]),
                    b2n_gap_ep24=float(gap24_list[i]),
                    r08_gap_ep24=float(r08_gap24_list[i]),
                )
                for i in np.argsort(gap24_list)[::-1][:8]
            ],
        ),
        paired_bootstrap=dict(
            b2n_ep24_minus_ep4=boot_b2n_24_4,
            b2n_ep24_minus_ep8=boot_b2n_24_8,
            b2n_ep8_minus_ep4=boot_b2n_8_4,
            b2n_5to8GeV_ep24_minus_ep4=boot_b2n_58_24_4,
            unweighted_ep24_minus_ep4=boot_unw_24_4,
        ),
        kish_ess=ess_table,
    )
    report.write_json(os.path.join(out, "summary.json"), summary)

    # Print key results
    print("\n=== PAIRED BOOTSTRAP (B=10,000, same validation events) ===")
    for k, d in summary["paired_bootstrap"].items():
        print(f"  {k:28s}: diff={d['point_diff']:+.5f}, boot_SE={d['boot_se']:.5f} (lin_SE={d['se_linearized']:.5f}), "
              f"95% CI=[{d['ci95_lo']:+.5f}, {d['ci95_hi']:+.5f}], z={d['z_boot']:+.2f}, P(<=0)={d['p_le_0']:.4f}")

    print("\n=== KISH ESS (validation split, N_all=114,114, N_5-8=2,592) ===")
    for k, d in ess_table.items():
        s2 = d["by_sample_5to8"]["S2"]
        s3 = d["by_sample_5to8"]["S3"]
        print(f"  {k:20s}: ESS_all={d['ess_all']:8.1f} | 5-8GeV: share={100*d['weight_share_5to8']:5.1f}%, ESS={d['ess_5to8']:6.1f} "
              f"(S2: n={s2['n']}, share={100*s2['weight_share']:4.1f}%, ESS={s2['ess']:5.1f}; "
              f"S3: n={s3['n']}, share={100*s3['weight_share']:4.1f}%, ESS={s3['ess']:5.1f})")

    print(f"\n=== MEMORISATION SIGNATURE (B2n ep 24, 18 bins: Spearman r={spearman_r:.3f}, p={spearman_p:.2e}) ===")
    for row in summary["memorisation_correlation_ep24"]["top_bins"]:
        print(f"  {row['bin']:10s}: cum_draws={row['cum_draws_ep24']:7.1f}, B2n_gap24={row['b2n_gap_ep24']:+.4f}, r08_gap24={row['r08_gap_ep24']:+.4f}")


if __name__ == "__main__":
    main()
