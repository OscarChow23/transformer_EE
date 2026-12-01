#!/usr/bin/env python
"""No-retraining dropout-ON proxy for per-bin B2n training loss (3x6 grid + S3 1.5-3 GeV zoom).

Scores all 25 saved B2n checkpoints (epochs 0..24) with dropout ON (net.train(), torch.inference_mode(),
no parameter updates) on a stratified subset of the training split (100% of events in bins <= 50,000,
50,000 random events in larger bins), and verifies overall accuracy against:
  1. Full-dataset frozen train loss (from B2n.npz) to confirm stratified sampling error is negligible.
  2. train.log's exact batch-averaged `train_loss` (overall) at every epoch 0..24, for both:
     - end-of-epoch dropout-ON loss L_do(e)
     - mid-epoch trapezoidal proxy 0.5 * (L_do(e-1) + L_do(e)) for e >= 1
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import data, report, style  # noqa: E402

B2N_RUN = "/data/nova/chow/pcnumu-runs/r11/r11_sampler-B2n/fhc"
B2N_NPZ = "/data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves/per_event/B2n.npz"

BINS = [
    ("<1", 0.0, 1.0),
    ("1-1.5", 1.0, 1.5),
    ("1.5-3", 1.5, 3.0),
    ("3-5", 3.0, 5.0),
    ("5-8", 5.0, 8.0),
    (">=8", 8.0, np.inf),
]


def per_event_loss(out, tgt, kw):
    tot = torch.zeros(out.shape[0], dtype=out.dtype, device=out.device)
    for j, (name, c) in enumerate(zip(kw["base_loss_names"], kw["coefficients"])):
        assert name == "mean absolute percentage error"
        tot = tot + c * torch.abs(out[:, j] - tgt[:, j]) / (0.01 + torch.abs(tgt[:, j]))
    return tot


def wmean_se(losses_2d, w):
    sw = float(w.sum())
    w2 = w * w
    L = (losses_2d @ w) / sw
    se = np.sqrt(((losses_2d - L[:, None]) ** 2) @ w2) / sw
    return L, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-bin", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=4096)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    (md,) = glob.glob(os.path.join(B2N_RUN, "model_*"))
    cfg = json.load(open(os.path.join(md, "input.json")))
    tl, _ = data.parse_losses(os.path.join(B2N_RUN, "train.log"))
    logged_train = np.array([x[1] for x in tl], dtype=np.float64)
    logged_valid = np.array([x[2] for x in tl], dtype=np.float64)

    zb = np.load(B2N_NPZ)
    tr_E, tr_s, tr_r = zb["train_trueE"], zb["train_sample"], zb["train_rate"]
    va_E, va_s, va_r = zb["valid_trueE"], zb["valid_sample"], zb["valid_rate"]
    tr_off_full = zb["train"].astype(np.float64)
    va_off_full = zb["valid"].astype(np.float64)
    E = tr_off_full.shape[0]
    ep = np.arange(E)

    # Stratified subset of train indices (100% of sparse bins, max_per_bin of large bins)
    rng = np.random.default_rng(20261201)
    sel_idx = []
    bin_info = {}
    for s in (1, 2, 3):
        for bname, lo, hi in BINS:
            idx = np.flatnonzero((tr_s == s) & (tr_E >= lo) & (tr_E < hi))
            full_w_sum = float(tr_r[idx].sum())
            if len(idx) > a.max_per_bin:
                chosen = np.sort(rng.choice(idx, size=a.max_per_bin, replace=False))
            else:
                chosen = idx
            sel_idx.append(chosen)
            bin_info[(s, bname)] = dict(n_full=len(idx), n_sub=len(chosen), full_w_sum=full_w_sum)
    sel_idx = np.sort(np.concatenate(sel_idx))
    print(f"Stratified train subset: {len(sel_idx):,} / {len(tr_E):,} events ({100*len(sel_idx)/len(tr_E):.1f}%)", flush=True)

    # Compute Horvitz-Thompson weight per selected event so overall weighted mean is unbiased
    ht_w = np.empty(len(sel_idx), dtype=np.float64)
    sub_E, sub_s, sub_r = tr_E[sel_idx], tr_s[sel_idx], tr_r[sel_idx]
    for s in (1, 2, 3):
        for bname, lo, hi in BINS:
            m = (sub_s == s) & (sub_E >= lo) & (sub_E < hi)
            scale = bin_info[(s, bname)]["full_w_sum"] / float(sub_r[m].sum())
            ht_w[m] = sub_r[m] * scale

    # Verify stratified subset reproduces full-dataset frozen train loss
    full_L_off, _ = wmean_se(tr_off_full, tr_r)
    sub_L_off, _ = wmean_se(tr_off_full[:, sel_idx], ht_w)
    max_sub_diff = float(np.max(np.abs(sub_L_off - full_L_off)))
    print(f"Stratified check vs full frozen train: max |diff| = {max_sub_diff:.6f}", flush=True)

    # Materialise ONLY sel_idx on GPU using the library's own dataset & normalisation
    from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # pylint: disable=C0415
    from transformer_ee.model import create_model  # pylint: disable=C0415
    from transformer_ee.utils import get_gpu  # pylint: disable=C0415

    trainloader, _, _, stat = get_train_valid_test_dataloader(cfg)
    saved_stat = json.load(open(os.path.join(md, "trainset_stat.json")))
    assert all(np.allclose(saved_stat[k], stat[k], rtol=1e-12, atol=0) for k in stat)
    ds = trainloader.dataset
    ds.use_cache = False
    sub_ds = torch.utils.data.Subset(ds, sel_idx.tolist())
    loader = torch.utils.data.DataLoader(sub_ds, batch_size=4096, shuffle=False, num_workers=12)
    parts = [[] for _ in range(4)]
    for bt in loader:
        for p, x in zip(parts, bt[:4]):
            p.append(x)
    vec, sca, msk, tgt = (torch.cat(p) for p in parts)
    assert np.allclose(tgt[:, 0].numpy(), sub_E, rtol=1e-5, atol=1e-5)

    device = get_gpu()
    ntok = (~msk).sum(1)
    order = torch.argsort(ntok, stable=True)
    g_vec = vec[order].to(device)
    g_sca = sca[order].to(device)
    g_msk = msk[order].to(device)
    g_tgt = tgt[order].to(device)
    g_ntok = ntok[order].to(device)
    g_order = order.to(device)
    del vec, sca, msk, tgt
    print(f"Materialised subset on GPU in {time.time() - t0:.1f}s", flush=True)

    # Score all 25 checkpoints with dropout ON (net.train(), no grad)
    kw = cfg["loss"]["kwargs"]
    net = create_model(cfg).to(device)
    tr_on_sub = np.empty((E, len(sel_idx)), dtype=np.float64)
    n_sub = len(sel_idx)
    for e in range(E):
        t_ep = time.time()
        ckpt = os.path.join(md, f"last_model_epoch_{e:04d}.zip")
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.train()  # dropout ON (p = 0.3), no BatchNorm in Transformer_EE_MV
        torch.manual_seed(20261201 + e)
        torch.cuda.manual_seed_all(20261201 + e)
        buf = torch.empty(n_sub, dtype=torch.float32, device=device)
        with torch.inference_mode():
            for i in range(0, n_sub, a.batch):
                L = max(int(g_ntok[i:i + a.batch].max()), 1)
                out_p = net.forward(g_vec[i:i + a.batch, :L], g_sca[i:i + a.batch], g_msk[i:i + a.batch, :L])
                buf[i:i + len(out_p)] = per_event_loss(out_p, g_tgt[i:i + a.batch], kw)
        unsorted = torch.empty_like(buf)
        unsorted[g_order] = buf
        tr_on_sub[e] = unsorted.double().cpu().numpy()
        if e % 5 == 0 or e == E - 1:
            print(f"  epoch {e:2d} scored in {time.time() - t_ep:.1f}s", flush=True)

    # Overall accuracy check vs train.log
    overall_do, _ = wmean_se(tr_on_sub, ht_w)
    overall_mid = np.empty(E, dtype=np.float64)
    overall_mid[0] = np.nan
    overall_mid[1:] = 0.5 * (overall_do[:-1] + overall_do[1:])

    diff_e = overall_do - logged_train
    diff_mid = overall_mid[1:] - logged_train[1:]
    print("\n=== ACCURACY CHECK vs train.log (overall B2n train_loss) ===")
    print(f"  End-of-epoch dropout-ON (ep 0):     proxy={overall_do[0]:.4f}, logged={logged_train[0]:.4f}, diff={diff_e[0]:+.4f}")
    print(f"  End-of-epoch dropout-ON (ep 1..24): mean diff={diff_e[1:].mean():+.5f}, max |diff|={np.max(np.abs(diff_e[1:])):.5f}")
    print(f"  Mid-epoch avg 0.5*(e-1+e) (ep 1..24): mean diff={diff_mid.mean():+.5f}, max |diff|={np.max(np.abs(diff_mid)):.5f}")
    print(f"  Mid-epoch avg (ep 2..24):           mean diff={diff_mid[1:].mean():+.5f}, max |diff|={np.max(np.abs(diff_mid[1:])):.5f}")

    # Save accuracy CSV
    with open(os.path.join(out, "overall_accuracy_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "logged_train", "dropout_on_end", "diff_end", "dropout_on_mid", "diff_mid", "frozen_train_off", "logged_valid"])
        for e in range(E):
            w.writerow([e, logged_train[e], overall_do[e], diff_e[e],
                        "" if e == 0 else overall_mid[e], "" if e == 0 else (overall_mid[e] - logged_train[e]),
                        full_L_off[e], logged_valid[e]])

    # --- Plot 1: 3x6 grid with dropout-ON train proxy + valid + faint frozen train ---
    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415

    tot_va_w = float(va_r.sum())
    fig, axes = plt.subplots(3, 6, figsize=(18.5, 9.4), sharex=True)
    s3_15_3 = {}

    for r_idx, s in enumerate((1, 2, 3)):
        for c_idx, (bname, lo, hi) in enumerate(BINS):
            ax = axes[r_idx, c_idx]
            mt_sub = (sub_s == s) & (sub_E >= lo) & (sub_E < hi)
            mt_full = (tr_s == s) & (tr_E >= lo) & (tr_E < hi)
            mv = (va_s == s) & (va_E >= lo) & (va_E < hi)

            Lt_on, se_on = wmean_se(tr_on_sub[:, mt_sub], sub_r[mt_sub])
            Lt_mid = np.r_[np.nan, 0.5 * (Lt_on[:-1] + Lt_on[1:])]
            Lt_off, _ = wmean_se(tr_off_full[:, mt_full], tr_r[mt_full])
            Lv, se_v = wmean_se(va_off_full[:, mv], va_r[mv])
            share = float(va_r[mv].sum() / tot_va_w)
            contrib_4_24 = share * float(Lv[24] - Lv[4])

            if (s, bname) == (3, "1.5-3"):
                s3_15_3 = dict(Lt_on=Lt_on, se_on=se_on, Lt_mid=Lt_mid, Lt_off=Lt_off, Lv=Lv, se_v=se_v, share=share)

            ax.plot(ep, Lt_off, color=style.SERIES[1]["color"], lw=1.1, alpha=0.45, label="Frozen train (dropout OFF)")
            ax.plot(ep, Lt_on, color=style.MUTED, ls="--", lw=1.6, label="Train proxy (dropout ON, end-of-ep)")
            ax.plot(ep[1:], Lt_mid[1:], color="#2c3e50", ls=":", lw=1.4, label="Train proxy (dropout ON, mid-ep)")
            ax.fill_between(ep, Lv - se_v, Lv + se_v, color=style.SERIES[2]["color"], alpha=0.22, lw=0)
            ax.plot(ep, Lv, color=style.SERIES[2]["color"], lw=1.7, label="Valid (end-of-ep, dropout OFF)")

            if r_idx == 0:
                ax.set_title(f"{bname} GeV", fontsize=10.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"Sample {s}\nB2n-weighted loss", fontsize=9.5)
            if r_idx == 2:
                ax.set_xlabel("Epoch", fontsize=9.5)
            ax.text(0.03, 0.96, f"w-share={100*share:.1f}%\nΔv(4→24)={Lv[24]-Lv[4]:+.4f}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
            ax.set_xlim(-0.5, 24.5)
            if contrib_4_24 > 0.002:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#c0392b")
                    sp.set_linewidth(1.8)
    axes[0, 0].legend(loc="lower left", fontsize=7.2, frameon=True)
    fig.suptitle("r11_sampler-B2n (FHC): Valid (red) vs Dropout-ON train proxy (dashed/dotted) by (sample, trueE bin)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    style.save(fig, out, "b2n_dropout_on_3x6_grid",
               caption="B2n-weighted per-bin validation loss (red, dropout OFF) vs dropout-ON training loss proxy (dashed grey = end-of-epoch, dotted dark = mid-epoch 0.5*(e-1+e) for e>=1) and frozen dropout-OFF training loss (faint blue).")

    # --- Plot 2: 2-panel zoom (Left: S3 1.5-3 GeV; Right: Overall accuracy check vs train.log) ---
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    d = s3_15_3
    ax_l.plot(ep, d["Lt_off"], color=style.SERIES[1]["color"], lw=1.6, alpha=0.65, label="Frozen train (dropout OFF)")
    ax_l.plot(ep, d["Lt_on"], color=style.MUTED, ls="--", marker="o", ms=3.5, mfc="white", lw=1.8,
              label="Train proxy (dropout ON, end-of-ep)")
    ax_l.plot(ep[1:], d["Lt_mid"][1:], color="#2c3e50", ls=":", lw=1.8,
              label="Train proxy (dropout ON, mid-ep avg)")
    ax_l.fill_between(ep, d["Lv"] - d["se_v"], d["Lv"] + d["se_v"], color=style.SERIES[2]["color"], alpha=0.22, lw=0)
    ax_l.plot(ep, d["Lv"], color=style.SERIES[2]["color"], marker="^", ms=3.5, lw=1.9,
              label="Valid (end-of-ep, dropout OFF)")
    style.labels(ax_l, "Epoch", "B2n-weighted loss")
    ax_l.set_title("Zoom: Sample 3, 1.5–3 GeV (w-share = 8.0%, ESS = 13,731)", fontsize=10.5)
    ax_l.set_xlim(-0.5, 24.5)
    ax_l.legend(loc="upper right", fontsize=8.3, frameon=True)

    ax_r.plot(ep, logged_train, color="black", lw=2.2, marker="o", ms=4, label="Exact logged train_loss (train.log, batch-avg)")
    ax_r.plot(ep, overall_do, color=style.MUTED, ls="--", lw=1.8, label="Overall proxy: dropout ON (end-of-ep)")
    ax_r.plot(ep[1:], overall_mid[1:], color=style.SERIES[0]["color"], ls=":", lw=2.2,
              label="Overall proxy: dropout ON (mid-ep avg, ep 1–24)")
    ax_r.plot(ep, logged_valid, color=style.SERIES[2]["color"], lw=1.6, alpha=0.75, label="Exact logged valid (B2n-weighted)")
    style.labels(ax_r, "Epoch", "Overall B2n-weighted loss")
    ax_r.set_title(f"Accuracy check (overall): mid-ep proxy vs train.log\n(ep 2–24 mean diff = {diff_mid[1:].mean():+.4f}, max |diff| = {np.max(np.abs(diff_mid[1:])):.4f})", fontsize=10)
    ax_r.set_xlim(-0.5, 24.5)
    ax_r.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig2.suptitle("r11_sampler-B2n: S3 1.5–3 GeV with dropout-ON training proxy (left) & exact accuracy check (right)", fontsize=12)
    fig2.tight_layout()
    style.save(fig2, out, "b2n_s3_1p5to3_zoom",
               caption="Left: Sample 3, 1.5-3 GeV B2n-weighted validation loss vs dropout-ON training loss proxy (end-of-epoch and mid-epoch average) and frozen dropout-OFF train loss. Right: validation of the proxy overall against train.log's exact batch-averaged train_loss.")

    report.write_json(os.path.join(out, "summary.json"), dict(
        n_train_subset=int(n_sub),
        n_train_full=int(len(tr_E)),
        max_stratified_diff_vs_full_off=max_sub_diff,
        ep0_diff_end=float(diff_e[0]),
        ep1_24_end_mean_diff=float(diff_e[1:].mean()),
        ep1_24_end_max_abs_diff=float(np.max(np.abs(diff_e[1:]))),
        ep1_24_mid_mean_diff=float(diff_mid.mean()),
        ep1_24_mid_max_abs_diff=float(np.max(np.abs(diff_mid))),
        ep2_24_mid_mean_diff=float(diff_mid[1:].mean()),
        ep2_24_mid_max_abs_diff=float(np.max(np.abs(diff_mid[1:]))),
    ))


if __name__ == "__main__":
    main()
