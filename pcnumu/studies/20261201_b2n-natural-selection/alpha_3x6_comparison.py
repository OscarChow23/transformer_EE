#!/usr/bin/env python
"""Weighted 3x6 (sample, trueE bin) frozen train vs valid plots for alpha-flattening runs:
  1. r11_r08-50ep (from cached per_event/r08-50ep.npz, all 50 epochs, full train & valid)
  2. r12_flat-ext-s1none (GPU replay of all 50 checkpoints, full valid + stratified train subset <=50k/bin,
     scored with its own PerSampleFlatWeights: S1 alpha=1e6, S2 alpha=0.1, S3 alpha=0.04)

No retraining, no modification of existing outputs.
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
from pcnumu.core import epochs as ep_mod, report, style  # noqa: E402

R08_50EP_NPZ = "/data/nova/chow/pcnumu-analysis/studies/20261130_alpha-vs-sampler-weights/results/per_event/r08-50ep.npz"
S1NONE_RUN = "/data/nova/chow/pcnumu-runs/r12/r12_flat-ext-s1none/fhc"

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
    ess = (sw * sw) / float(w2.sum())
    return L, se, ess


def plot_3x6(out, fname, title, caption, tr_l, va_l, tr_E, tr_s, tr_w, va_E, va_s, va_w):
    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415

    E = va_l.shape[0]
    ep = np.arange(E)
    tot_va_w = float(va_w.sum())
    fig, axes = plt.subplots(3, 6, figsize=(18.5, 9.4), sharex=True)
    rows = []

    for r_idx, s in enumerate((1, 2, 3)):
        for c_idx, (bname, lo, hi) in enumerate(BINS):
            ax = axes[r_idx, c_idx]
            mt = (tr_s == s) & (tr_E >= lo) & (tr_E < hi)
            mv = (va_s == s) & (va_E >= lo) & (va_E < hi)
            Lt, se_t, _ = wmean_se(tr_l[:, mt], tr_w[mt])
            Lv, se_v, ess_v = wmean_se(va_l[:, mv], va_w[mv])
            share = float(va_w[mv].sum() / tot_va_w)
            d_4_24 = float(Lv[24] - Lv[4])
            c_4_24 = share * d_4_24
            d_4_last = float(Lv[-1] - Lv[4])
            c_4_last = share * d_4_last
            rows.append(dict(
                sample=s, bin=bname, n_valid=int(mv.sum()), w_share=share, ess_valid=ess_v,
                L_ep4=float(Lv[4]), L_ep24=float(Lv[24]), L_last=float(Lv[-1]),
                d_4_24=d_4_24, contrib_4_24=c_4_24, d_4_last=d_4_last, contrib_4_last=c_4_last,
                gap_ep24=float(Lv[24] - Lt[24]), gap_last=float(Lv[-1] - Lt[-1]),
            ))

            ax.fill_between(ep, Lt - se_t, Lt + se_t, color=style.SERIES[1]["color"], alpha=0.22, lw=0)
            ax.plot(ep, Lt, color=style.SERIES[1]["color"], lw=1.6, label="Frozen train (own-w)")
            ax.fill_between(ep, Lv - se_v, Lv + se_v, color=style.SERIES[2]["color"], alpha=0.22, lw=0)
            ax.plot(ep, Lv, color=style.SERIES[2]["color"], lw=1.6, label="Valid (own-w)")
            if r_idx == 0:
                ax.set_title(f"{bname} GeV", fontsize=10.5, pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"Sample {s}\nWeighted loss", fontsize=9.5)
            if r_idx == 2:
                ax.set_xlabel("Epoch", fontsize=9.5)
            ax.text(0.03, 0.96,
                    f"w-share={100*share:.1f}%, ESS={ess_v:.0f}\nΔ(4→24)={d_4_24:+.4f} ({c_4_24:+.5f})\nΔ(4→{E-1})={d_4_last:+.4f} ({c_4_last:+.5f})",
                    transform=ax.transAxes, va="top", ha="left", fontsize=6.9,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
            ax.set_xlim(-0.5, E - 0.5)
            if c_4_last > 0.002 or c_4_24 > 0.002:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#c0392b")
                    sp.set_linewidth(1.8)
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle(title, fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    style.save(fig, out, fname, caption=caption)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-bin", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=4096)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    # 1. r11_r08-50ep from cache
    print("=== 1. r11_r08-50ep (from cache) ===", flush=True)
    zr = np.load(R08_50EP_NPZ)
    r08_rows = plot_3x6(
        out, "r08_50ep_weighted_3x6",
        "r11_r08-50ep (FHC, alpha flattening): own-WEIGHTED frozen train vs valid by (sample, trueE bin)",
        "r11_r08-50ep (PerSampleFlatWeights: S1 a=0.05, S2/S3 a=0.02) frozen train (blue) vs valid (red) across epochs 0-49, weighted by own r08 weights. Annotations show weight share, Kish ESS, Δ(4->24) (contrib), and Δ(4->49) (contrib).",
        zr["train"].astype(np.float64), zr["valid"].astype(np.float64),
        zr["train_trueE"], zr["train_sample"], zr["train_w08"].astype(np.float64),
        zr["valid_trueE"], zr["valid_sample"], zr["valid_w08"].astype(np.float64),
    )
    with open(os.path.join(out, "r08_50ep_3x6_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r08_rows[0].keys()))
        w.writeheader()
        w.writerows(r08_rows)
    print(f"r08-50ep overall Δ(4→24)={sum(r['contrib_4_24'] for r in r08_rows):+.5f}, Δ(4→49)={sum(r['contrib_4_last'] for r in r08_rows):+.5f}", flush=True)

    # 2. r12_flat-ext-s1none GPU replay (full valid + stratified train subset)
    print("\n=== 2. r12_flat-ext-s1none (GPU replay, 50 epochs) ===", flush=True)
    t0 = time.time()
    (md,) = glob.glob(os.path.join(S1NONE_RUN, "model_*"))
    cfg = json.load(open(os.path.join(md, "input.json")))
    n_ep = cfg["model"]["epochs"]
    log_rows, _, done = ep_mod.parse_log(os.path.join(S1NONE_RUN, "train.log"))
    assert done and len(log_rows) == n_ep
    logged_ck = np.array([r[1] for r in log_rows], dtype=np.float64)
    logged_unw = np.array([r[3] for r in log_rows], dtype=np.float64)

    from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # pylint: disable=C0415
    from transformer_ee.model import create_model  # pylint: disable=C0415
    from transformer_ee.utils import get_gpu  # pylint: disable=C0415

    trainloader, validloader, _, stat = get_train_valid_test_dataloader(cfg)
    saved_stat = json.load(open(os.path.join(md, "trainset_stat.json")))
    assert all(np.allclose(saved_stat[k], stat[k], rtol=1e-12, atol=0) for k in stat)

    tr_df = trainloader.dataset.df
    va_df = validloader.dataset.df
    tr_E_all = tr_df["trueE"].to_numpy().astype(np.float64)
    tr_s_all = tr_df["sample"].to_numpy().astype(np.int64)
    va_E = va_df["trueE"].to_numpy().astype(np.float64)
    va_s = va_df["sample"].to_numpy().astype(np.int64)

    weighter = validloader.dataset.weighter
    tr_w_all = weighter.getweight(tr_E_all, tr_s_all).astype(np.float64)
    va_w = weighter.getweight(va_E, va_s).astype(np.float64)

    # Stratified train subset (<= 50k/bin; 100% of sparse bins)
    rng = np.random.default_rng(20261201)
    sel_idx = []
    for s in (1, 2, 3):
        for _, lo, hi in BINS:
            idx = np.flatnonzero((tr_s_all == s) & (tr_E_all >= lo) & (tr_E_all < hi))
            chosen = np.sort(rng.choice(idx, size=a.max_per_bin, replace=False)) if len(idx) > a.max_per_bin else idx
            sel_idx.append(chosen)
    sel_idx = np.sort(np.concatenate(sel_idx))
    tr_E = tr_E_all[sel_idx]
    tr_s = tr_s_all[sel_idx]
    tr_w = tr_w_all[sel_idx]
    print(f"s1none train subset: {len(sel_idx):,} / {len(tr_E_all):,}; valid full: {len(va_E):,}", flush=True)

    device = get_gpu()
    gpu = {}
    for split, ds, indices in (("train", trainloader.dataset, sel_idx.tolist()),
                               ("valid", validloader.dataset, None)):
        ds.use_cache = False
        use_ds = torch.utils.data.Subset(ds, indices) if indices is not None else ds
        loader = torch.utils.data.DataLoader(use_ds, batch_size=4096, shuffle=False, num_workers=12)
        parts = [[] for _ in range(4)]
        for bt in loader:
            for p, x in zip(parts, bt[:4]):
                p.append(x)
        vec, sca, msk, tgt = (torch.cat(p) for p in parts)
        ntok = (~msk).sum(1)
        order = torch.argsort(ntok, stable=True)
        gpu[split] = dict(
            vec=vec[order].to(device), sca=sca[order].to(device), msk=msk[order].to(device),
            tgt=tgt[order].to(device), ntok=ntok[order].to(device), order=order.to(device),
        )
        del vec, sca, msk, tgt
    print(f"Materialised s1none train subset + full valid on GPU in {time.time() - t0:.1f}s", flush=True)

    kw = cfg["loss"]["kwargs"]
    net = create_model(cfg).to(device)
    s1n_tr = np.empty((n_ep, len(sel_idx)), dtype=np.float64)
    s1n_va = np.empty((n_ep, len(va_E)), dtype=np.float64)

    for e in range(n_ep):
        t_ep = time.time()
        ckpt = os.path.join(md, f"last_model_epoch_{e:04d}.zip")
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.eval()
        with torch.inference_mode():
            for split, arr in (("train", s1n_tr), ("valid", s1n_va)):
                g = gpu[split]
                n = len(g["tgt"])
                buf = torch.empty(n, dtype=torch.float32, device=device)
                for i in range(0, n, a.batch):
                    L = max(int(g["ntok"][i:i + a.batch].max()), 1)
                    out_p = net.forward(g["vec"][i:i + a.batch, :L], g["sca"][i:i + a.batch], g["msk"][i:i + a.batch, :L])
                    buf[i:i + len(out_p)] = per_event_loss(out_p, g["tgt"][i:i + a.batch], kw)
                unsorted = torch.empty_like(buf)
                unsorted[g["order"]] = buf
                arr[e] = unsorted.double().cpu().numpy()
        if e % 10 == 0 or e == n_ep - 1:
            print(f"  s1none epoch {e:2d}/{n_ep-1} scored in {time.time() - t_ep:.1f}s", flush=True)

    # Verify valid weighted & unweighted vs train.log
    va_L_w, _, va_ess = wmean_se(s1n_va, va_w)
    va_L_u = s1n_va.mean(axis=1)
    max_rel_u = float(np.max(np.abs(va_L_u - logged_unw) / np.maximum(np.abs(logged_unw), 1e-12)))
    max_rel_w = float(np.max(np.abs(va_L_w - logged_ck) / np.maximum(np.abs(logged_ck), 1e-12)))
    print(f"s1none valid check vs train.log: unweighted max rel diff={max_rel_u:.2e}, weighted (per-event vs 256-batch hist)={max_rel_w:.2e}, ESS={va_ess:.1f}", flush=True)

    s1n_rows = plot_3x6(
        out, "r12_s1none_weighted_3x6",
        "r12_flat-ext-s1none (FHC, alpha flattening: S1 unflattened, S2 a=0.1, S3 a=0.04): own-WEIGHTED train vs valid",
        "r12_flat-ext-s1none frozen train (blue, stratified <=50k/bin) vs full valid (red) across epochs 0-49, weighted by own PerSampleFlatWeights. Annotations show weight share, Kish ESS, Δ(4->24) (contrib), and Δ(4->49) (contrib).",
        s1n_tr, s1n_va, tr_E, tr_s, tr_w, va_E, va_s, va_w,
    )
    with open(os.path.join(out, "r12_s1none_3x6_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s1n_rows[0].keys()))
        w.writeheader()
        w.writerows(s1n_rows)

    print(f"\ns1none overall Δ(4→24)={sum(r['contrib_4_24'] for r in s1n_rows):+.5f}, Δ(4→49)={sum(r['contrib_4_last'] for r in s1n_rows):+.5f}")
    print("\nTop bins by weight share in r12_flat-ext-s1none:")
    for r in sorted(s1n_rows, key=lambda x: x["w_share"], reverse=True)[:8]:
        print(f"  S{r['sample']} {r['bin']:5s}: w-share={100*r['w_share']:5.1f}%, ESS={r['ess_valid']:7.1f}, "
              f"Δ(4→24)={r['d_4_24']:+.4f} (contrib={r['contrib_4_24']:+.5f}), Δ(4→49)={r['d_4_last']:+.4f} (contrib={r['contrib_4_last']:+.5f}), gap49={r['gap_last']:+.4f}")
    print("\nS2/S3 5-8 GeV specifically in r12_flat-ext-s1none:")
    for r in s1n_rows:
        if r["sample"] in (2, 3) and r["bin"] == "5-8":
            print(f"  S{r['sample']} {r['bin']:5s}: w-share={100*r['w_share']:5.1f}%, ESS={r['ess_valid']:7.1f}, "
                  f"L4={r['L_ep4']:.4f}->L24={r['L_ep24']:.4f}->L49={r['L_last']:.4f}, gap24={r['gap_ep24']:+.4f}, gap49={r['gap_last']:+.4f}")

    report.write_json(os.path.join(out, "summary.json"), dict(
        r08_50ep_overall_d_4_24=float(sum(r["contrib_4_24"] for r in r08_rows)),
        r08_50ep_overall_d_4_49=float(sum(r["contrib_4_last"] for r in r08_rows)),
        r12_s1none_overall_d_4_24=float(sum(r["contrib_4_24"] for r in s1n_rows)),
        r12_s1none_overall_d_4_49=float(sum(r["contrib_4_last"] for r in s1n_rows)),
        r12_s1none_valid_ess=float(va_ess),
        r12_s1none_unw_check_max_rel=max_rel_u,
        r12_s1none_w_check_max_rel=max_rel_w,
    ))


if __name__ == "__main__":
    main()
