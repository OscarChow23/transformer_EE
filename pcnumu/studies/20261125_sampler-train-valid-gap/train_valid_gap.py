#!/usr/bin/env python
"""Train-vs-validation loss gap of the four FHC balanced-sampler models, scored afresh at saved checkpoints.

    python -I pcnumu/studies/20261125_sampler-train-valid-gap/train_valid_gap.py \
        --out /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-train-valid-gap

Question: is the train-vs-validation gap of r11_sampler-A, -A-flat8, -B2n and -Ccap10 real overfitting, is the
logged (matched) validation loss computed correctly, and which (sample, true-energy) bins drive any gap? No training:
only saved checkpoints are read; nothing is written near the runs.

What is scored. Per run, the checkpoints of its picks.json (smoothed = the official pick, raw) and the last epoch.
Every event of the full train split and the full valid split is scored once, in eval mode (dropout off, no noise:
the sampler configs have no noise block), with the library's own loader, normalisation and model factory, from the
run's input.json. The per-event loss is the training loss's summand: sum_j c_j |pred_j - true_j| / (0.01 + |true_j|)
(linear_combination_loss of MAPE on trueE and trueLepE, c = 0.5, 0.5); every batch checks that its mean, plain and
weighted, equals linear_combination_loss on the same batch.

Weightings (an event weight w; in each split w is scaled to mean 1 over that split's rows, so sum w = N_split, and
the split's loss is the weighted mean L = sum w l / sum w):
  matched     the run's sampler rate (expected draws per event per epoch; transformer_ee.utils.sampler.fit_rates on
              the train rows, rates_of for both splits). On the train split L is the expected per-draw training loss
              of the fixed (eval-mode) model; on the valid split it is the logged `checkpoint` loss. This is each
              model's own objective, so matched train vs matched valid answers "does this model overfit its own
              target?". Values differ per run and are not comparable across runs.
  realized    train only: the draws the sampler actually made in that epoch (draw_counts.npz row = epoch).
  r08         shared: the r08 PerSampleFlatWeights map (the `weight` block, fitted on train, identical in all four
              configs). Same target population for every model: the cross-scheme comparison.
  unweighted  shared: the natural MC population (w = 1).
Uncertainties: SE of a weighted mean = sqrt(sum w^2 (l - L)^2) / sum w (events independent; no seed variation);
gap SE adds the two splits' SEs in quadrature (disjoint events). ESS = (sum w)^2 / sum w^2.

Bins: the sampler's own cells per sample (<1, 0.25 GeV to 5, 0.5 GeV to 8, >8 GeV true trueE). Per bin and split:
events, total weight (on the mean-1 scale), weight share p, weighted mean loss L_b, contribution p L_b (contributions
sum to the split's loss). Gap contribution = p_v L_bv - p_t L_bt (sums to the gap), split exactly into
p_t (L_bv - L_bt) (loss difference at train composition) + (p_v - p_t) L_bv (composition; nonzero only through
split fluctuations, as the split is a per-event hash). A bin is SPARSE when it has fewer than 100 valid events
(about a 10% relative SE on its mean loss); `valid_var_share` is the bin's share of the valid loss's variance.

Logged-value check: at each scored epoch, the recomputed valid losses are compared with train.log's valid_full line:
checkpoint (event mean of matched-weighted loss: the same reducer), unweighted (event mean: same reducer) and
weight_block (historical reducer: mean over consecutive 256-row batches of mean(w_r08 l), rebuilt from the per-event
losses in file order). The logged train_loss (train mode, dropout on, model changing during the epoch, sampled draws,
4 decimals) is shown for context only: its definition does not agree with any recomputed number.

Outputs (refuses an existing --out): README.md (method + tables), summary.json (+ .sha256), per_bin.csv,
logged_check.csv, groups.csv, cross_scheme.csv, per_event_losses.npz (float32 losses, file-order rows of each split),
figures (house style, with captions), provenance.json.
"""
import argparse
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import epochs as ep_mod  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import GIT, ID_COLUMNS, code_hashes, code_version, parse_losses, sha256_file  # noqa: E402

R11 = "/data/nova/chow/pcnumu-runs/r11"
RUNS = ["r11_sampler-A", "r11_sampler-A-flat8", "r11_sampler-B2n", "r11_sampler-Ccap10"]
TEST_FP = "20be926adaf557259fb74d05552e3337fc94c04fd2e813b6f29850afc9b43118"  # frozen FHC test fingerprint
RULES = ["smoothed", "raw", "last"]
OFFICIAL = "smoothed"
SPARSE_N = 100
HIGH_E = 5.0
HIST_VALID_BATCH = 256  # batch_size_valid of the four configs (checked)
SAME_KEYS = ["data_path", "dataframe_type", "split_column", "vector", "scalar", "target", "max_num_prongs", "weight",
             "loss", "model", "batch_size_valid"]
WEIGHTINGS = ["matched", "realized", "r08", "unweighted"]


# ---------------------------------------------------------------- inputs
def resolve_run(name):
    run_dir = os.path.join(R11, name, "fhc")
    picks = json.load(open(os.path.join(run_dir, "picks", "picks.json")))
    model_dir = picks["model_dir"]
    sc = json.load(open(os.path.join(run_dir, "picks", f"scorecard_{OFFICIAL}", "scorecard.json")))
    if sc["run_dir"] != run_dir or picks["test_fingerprint"] != TEST_FP:
        sys.exit(f"{name}: scorecard run_dir or test fingerprint does not match")
    cfg = json.load(open(os.path.join(model_dir, "input.json")))
    eff = json.load(open(os.path.join(run_dir, "effective_config.json")))
    if cfg != eff:
        sys.exit(f"{name}: model input.json differs from effective_config.json")
    if "noise" in cfg or not cfg.get("sampler"):
        sys.exit(f"{name}: expected a sampler config without noise")
    n_ep = picks["epochs"]
    ckpts = {"smoothed": picks["picks"]["smoothed"]["epoch"], "raw": picks["picks"]["raw"]["epoch"], "last": n_ep - 1}
    for rule in ("smoothed", "raw"):  # the picked folder's checkpoint link must be the same file
        link = os.path.join(run_dir, "picks", f"picked_{rule}", f"last_model_epoch_{ckpts[rule]:04d}.zip")
        if rule != "raw" and os.path.realpath(link) != os.path.realpath(os.path.join(model_dir, f"last_model_epoch_{ckpts[rule]:04d}.zip")):
            sys.exit(f"{name}: picked_{rule} does not link to epoch {ckpts[rule]}")
    rows, ep_lines, done = ep_mod.parse_log(os.path.join(run_dir, "train.log"))
    if not done or [r[0] for r in rows] != list(range(n_ep)):
        sys.exit(f"{name}: train.log incomplete")
    logged = {r[0]: dict(checkpoint=r[1], weight_block=r[2], unweighted=r[3]) for r in rows}
    tl, _ = parse_losses(os.path.join(run_dir, "train.log"))
    for e, tr, va in tl:
        logged[e]["train_loss_printed"], logged[e]["valid_loss_printed"] = tr, va
    files = {f: os.path.join(model_dir, f) for f in ("input.json", "trainset_stat.json", "checkpoint_metadata.json",
                                                      "draw_counts.npz")}
    files.update({"effective_config.json": os.path.join(run_dir, "effective_config.json"),
                  "train.log": os.path.join(run_dir, "train.log"),
                  "picks.json": os.path.join(run_dir, "picks", "picks.json")})
    for e in sorted(set(ckpts.values())):
        files[f"last_model_epoch_{e:04d}.zip"] = os.path.join(model_dir, f"last_model_epoch_{e:04d}.zip")
    return dict(name=name, short=name.replace("r11_sampler-", ""), run_dir=run_dir, model_dir=model_dir, cfg=cfg,
                epochs=n_ep, ckpts=ckpts, logged=logged, files=files)


def fingerprint(df):
    cols = [c for c in ID_COLUMNS if c in df.columns] + ["sample"]
    return hashlib.sha256(df.select(cols).write_csv().encode()).hexdigest(), cols


# ---------------------------------------------------------------- scoring
def per_event_loss(out, tgt, kw):
    """The summand of linear_combination_loss (MAPE only, as in all four configs)."""
    import torch  # pylint: disable=C0415
    tot = torch.zeros(out.shape[0], dtype=out.dtype, device=out.device)
    for j, (name, c) in enumerate(zip(kw["base_loss_names"], kw["coefficients"])):
        if name != "mean absolute percentage error":
            raise ValueError(f"per-event loss only written for MAPE, got {name}")
        tot = tot + c * torch.abs(out[:, j] - tgt[:, j]) / (0.01 + torch.abs(tgt[:, j]))
    return tot


def score(runs, max_batches, batch, workers):
    import torch  # pylint: disable=C0415
    from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # pylint: disable=C0415
    from transformer_ee.model import create_model  # pylint: disable=C0415
    from transformer_ee.train.loss import linear_combination_loss  # pylint: disable=C0415
    from transformer_ee.utils import get_gpu  # pylint: disable=C0415

    cfg0 = runs[0]["cfg"]
    trainloader, validloader, _, stat = get_train_valid_test_dataloader(cfg0)
    for r in runs:  # same normalisation as every run trained with
        saved = json.load(open(r["files"]["trainset_stat.json"]))
        if set(saved) != set(stat) or any(not np.allclose(saved[k], stat[k], rtol=1e-12, atol=0) for k in stat):
            sys.exit(f"{r['name']}: recomputed train statistics differ from trainset_stat.json")
    ds = {"train": trainloader.dataset, "valid": validloader.dataset}
    for d in ds.values():
        d.use_cache = False  # every event is read once; no point holding 2.2M cached tensors
    device = get_gpu()
    nets = {}
    for r in runs:
        for rule, e in r["ckpts"].items():
            if (r["name"], e) in nets:
                continue
            net = create_model(r["cfg"]).to(device)
            net.load_state_dict(torch.load(r["files"][f"last_model_epoch_{e:04d}.zip"], map_location="cpu",
                                           weights_only=True))
            net.eval()
            assert not any(m.training for m in net.modules())
            nets[(r["name"], e)] = net
    kw = cfg0["loss"]["kwargs"]
    losses = {k: {} for k in nets}
    extra = {}
    worst = 0.0
    for split, d in ds.items():
        loader = torch.utils.data.DataLoader(d, batch_size=batch, shuffle=False, num_workers=workers)
        acc = {k: [] for k in nets}
        tgt0, wcols = [], []
        t0 = time.time()
        for b, bt in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            vec, sca, msk, tgt, wgt = [x.to(device) for x in bt]
            tgt0.append(tgt[:, 0].cpu().numpy())
            wcols.append(wgt.cpu().numpy().reshape(len(tgt), -1))
            ones = torch.ones((len(tgt), 1), device=device)
            with torch.inference_mode():
                for k, net in nets.items():
                    out = net.forward(vec, sca, msk)
                    pe = per_event_loss(out, tgt, kw)
                    for w in (ones, wgt[:, 0:1]):  # the summand reproduces the library's batch loss
                        ref = float(linear_combination_loss(out, tgt, weight=w, **kw))
                        got = float(torch.mean(pe * torch.squeeze(w)))
                        rel = abs(got - ref) / max(abs(ref), 1e-12)
                        worst = max(worst, rel)
                        if rel > 1e-5:
                            sys.exit(f"per-event loss mismatch {got} vs {ref} on {k} {split} batch {b}")
                    acc[k].append(pe.double().cpu().numpy())
            if b % 50 == 0:
                print(f"{split} batch {b}/{len(loader)} {time.time() - t0:.0f}s", flush=True)
        for k in nets:
            losses[k][split] = np.concatenate(acc[k])
        extra[split] = dict(tgt0=np.concatenate(tgt0), w=np.concatenate(wcols))
    n = {s: len(extra[s]["tgt0"]) for s in ds}
    import polars as pl  # pylint: disable=C0415
    meta = {}
    for s, d in ds.items():
        df = d.df.head(n[s])
        meta[s] = dict(y=df["trueE"].cast(pl.Float64).to_numpy(), smp=df["sample"].to_numpy().astype(np.int64))
        meta[s]["fingerprint"], meta[s]["fingerprint_columns"] = fingerprint(d.df)
        meta[s]["rows_total"] = d.df.height
        if not np.allclose(extra[s]["tgt0"], meta[s]["y"], rtol=1e-6, atol=1e-6):
            sys.exit(f"{s}: loader targets are not in dataframe row order")
    meta["valid"]["loader_w"] = extra["valid"]["w"]
    meta["r08_weighter"] = ds["valid"].weighter  # the train-fitted PerSampleFlatWeights (train_set's was nulled)
    meta["worst_batch_rel"] = worst
    return losses, meta


# ---------------------------------------------------------------- statistics
def wmean(l, w):
    sw = w.sum()
    if sw <= 0:
        return dict(L=float("nan"), se=float("nan"), n=int(len(l)), n_w=0, sum_w=0.0, ess=0.0)
    L = float((w * l).sum() / sw)
    return dict(L=L, se=float(np.sqrt((w ** 2 * (l - L) ** 2).sum()) / sw), n=int(len(l)),
                n_w=int((w > 0).sum()), sum_w=float(sw), ess=float(sw ** 2 / (w ** 2).sum()))


def mean1(w):
    return w / w.mean()


def bins_of(y, smp):
    from transformer_ee.utils import sampler as smpmod  # pylint: disable=C0415
    return (smp - 1) * smpmod.NC + smpmod._cells(y)  # pylint: disable=W0212


def above_edge(sampler_cfg, k, lo):
    edge = 8.0 if sampler_cfg["target"] == "flat8" else float(sampler_cfg["edges"][str(k)])
    return lo >= edge - 1e-9


def bin_table(lt, wt, bt, lv, wv, bv, sampler_cfg):
    from transformer_ee.utils import sampler as smpmod  # pylint: disable=C0415
    nb = 3 * smpmod.NC
    out = []
    Lv = (wv * lv).sum() / wv.sum() if wv is not None else None
    Swt, Swv = wt.sum(), (wv.sum() if wv is not None else None)
    var_tot = (wv ** 2 * (lv - Lv) ** 2).sum() if wv is not None else None
    for b in range(nb):
        k, c = b // smpmod.NC + 1, b % smpmod.NC
        lo, hi = float(smpmod.CELL_LO[c]), float(smpmod.CELL_HI[c])
        mt = bt == b
        row = dict(sample=k, cell=c, e_lo=lo, e_hi=hi, n_train=int(mt.sum()), sumw_train=float(wt[mt].sum()))
        row["share_train"] = row["sumw_train"] / Swt
        row["mean_train"] = float((wt[mt] * lt[mt]).sum() / wt[mt].sum()) if wt[mt].sum() > 0 else float("nan")
        row["contrib_train"] = row["share_train"] * row["mean_train"] if row["sumw_train"] > 0 else 0.0
        if wv is not None:
            mv = bv == b
            s = wmean(lv[mv], wv[mv])
            row.update(n_valid=int(mv.sum()), sumw_valid=s["sum_w"], share_valid=s["sum_w"] / Swv, mean_valid=s["L"],
                       se_mean_valid=s["se"], valid_var_share=float((wv[mv] ** 2 * (lv[mv] - Lv) ** 2).sum() / var_tot))
            row["contrib_valid"] = row["share_valid"] * s["L"] if s["sum_w"] > 0 else 0.0
            row["gap_contrib"] = row["contrib_valid"] - row["contrib_train"]
            if s["sum_w"] > 0 and row["sumw_train"] > 0:
                row["gap_lossdiff"] = row["share_train"] * (s["L"] - row["mean_train"])
                row["gap_composition"] = (row["share_valid"] - row["share_train"]) * s["L"]
            else:
                row["gap_lossdiff"], row["gap_composition"] = 0.0, row["gap_contrib"]
            row["sparse_valid"] = row["n_valid"] < SPARSE_N
        row["high_energy"] = lo >= HIGH_E
        row["above_edge"] = above_edge(sampler_cfg, k, lo)
        out.append(row)
    return out


GROUPS = {
    "sparse_valid (<100 valid events)": lambda r: r["sparse_valid"],
    "not sparse": lambda r: not r["sparse_valid"],
    "E >= 5 GeV": lambda r: r["high_energy"],
    "E < 5 GeV": lambda r: not r["high_energy"],
    "above own sampler edge": lambda r: r["above_edge"],
    "sparse and E >= 5 GeV": lambda r: r["sparse_valid"] and r["high_energy"],
    "S1": lambda r: r["sample"] == 1, "S2": lambda r: r["sample"] == 2, "S3": lambda r: r["sample"] == 3,
}


# ---------------------------------------------------------------- figures
def cell_x(rows):
    lo, hi = np.array([r["e_lo"] for r in rows]), np.array([r["e_hi"] for r in rows])
    return np.where(np.isinf(hi), lo + 0.25, 0.5 * (lo + hi)), np.where(np.isinf(hi), 0.25, 0.5 * (hi - lo))


def fig_run(out_dir, run, rows, summ, epoch):
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, constrained_layout=True)
    for i, k in enumerate((1, 2, 3)):
        rs = [r for r in rows if r["sample"] == k]
        x, xe = cell_x(rs)
        sp = np.array([r["sparse_valid"] for r in rs])
        mt, mv = np.array([r["mean_train"] for r in rs]), np.array([r["mean_valid"] for r in rs])
        sev = np.array([r["se_mean_valid"] for r in rs])
        ax = axes[0, i]
        ax.plot(x, mt, drawstyle="steps-mid", color=style.SERIES[0]["color"], ls="-", label="train (eval mode)")
        ax.errorbar(x[~sp], mv[~sp], yerr=sev[~sp], xerr=xe[~sp], fmt="o", ms=4, color=style.SERIES[2]["color"],
                    label="valid")
        ax.errorbar(x[sp], mv[sp], yerr=sev[sp], xerr=xe[sp], fmt="o", ms=5, mfc="white",
                    color=style.SERIES[2]["color"], label=f"valid, <{SPARSE_N} events")
        style.labels(ax, None, "Mean per-event loss" if i == 0 else None)
        style.tag(ax, f"FHC · {style.SAMPLE_STYLE[str(k)]['label'].split(':')[0]} · {run['short']} ep {epoch}")
        if i == 0:
            ax.legend(loc="center left", fontsize=10)
        ax = axes[1, i]
        g = np.array([r["gap_contrib"] for r in rs]) * 1e3
        ax.bar(x, g, width=2 * xe * 0.9, color=[style.BARS[1] if s else style.BARS[0] for s in sp])
        ax.axhline(0, color=style.MUTED, lw=0.8)
        style.labels(ax, style.E_TRUE, r"Gap contribution ($\times 10^{-3}$)" if i == 0 else None)
    cap = (f"{run['name']} (FHC), checkpoint epoch {epoch} ({OFFICIAL} pick). Top: weighted mean per-event loss "
           f"(0.5 MAPE trueE + 0.5 MAPE trueLepE) per sampler cell of true trueE, for the full train split (line) and "
           f"the full valid split (points, error bars = statistical SE of the bin mean; open points = fewer than "
           f"{SPARSE_N} valid events), each weighted by the run's sampler rate (matched). Tails <1 and >8 GeV drawn "
           f"at 0.5 and 8.25 GeV. Bottom: each cell's contribution to valid minus train matched loss "
           f"(p_v L_v - p_t L_t; bars sum to the gap {summ['gap']:+.4f} ± {summ['se_gap']:.4f}); red bars are "
           f"sparse cells. Errors exclude training-seed variation. Validation ESS {summ['ess_valid']:.0f} of "
           f"{summ['n_valid']} events.")
    style.save(fig, out_dir, f"gap_bins_{run['short']}", caption=cap)


def fig_cross(out_dir, cross):
    fig, axes = style.figure(ncols=2, size=(6.4, 4.8))
    for ax, wn in zip(axes, ("r08", "unweighted")):
        rs = [c for c in cross if c["weighting"] == wn]
        x = np.arange(len(rs))
        for j, (sp, lab) in enumerate((("train", "train"), ("valid", "valid"))):
            ax.errorbar(x + (j - 0.5) * 0.15, [c[f"L_{sp}"] for c in rs], yerr=[c[f"se_{sp}"] for c in rs],
                        fmt=style.SERIES[2 * j]["marker"], color=style.SERIES[2 * j]["color"], ls="none", label=lab)
        ax.set_xticks(x, [c["run"].replace("r11_sampler-", "") for c in rs])
        ax.set_xlim(-0.5, len(rs) - 0.5)
        style.labels(ax, "Model (official checkpoint)", "Weighted mean loss")
        style.tag(ax, f"FHC · {wn} weights")
        ax.legend(loc="upper right")
    cap = ("Mean per-event loss of the four sampler models at their official (smoothed) checkpoints on the full train "
           "and valid splits, under two shared evaluation weightings: the r08 per-sample flattening map (left) and "
           "the unweighted MC population (right). Same events and weights for every model, so values are comparable "
           "across models; error bars are statistical SEs of the weighted mean (no training-seed variation). Train "
           "values are in-sample for every model.")
    style.save(fig, out_dir, "cross_scheme_shared_weights", caption=cap)


# ---------------------------------------------------------------- main
def fmt(v, d=4):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--max-batches", type=int, default=0, help="development only: score this many batches per split")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=False)  # refuses an existing folder
    open(os.path.join(out, "INCOMPLETE"), "w").write("run in progress or failed\n")
    started = datetime.datetime.now().isoformat(timespec="seconds")
    version = code_version()
    git = GIT if os.path.exists(GIT) else "git"
    status = subprocess.run([git, "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout

    runs = [resolve_run(n) for n in a.runs]
    for r in runs[1:]:
        for k in SAME_KEYS:
            strip = (lambda c: {**c, "epochs": None}) if k == "model" else (lambda c: c)  # length may differ
            if strip(r["cfg"][k]) != strip(runs[0]["cfg"][k]):
                sys.exit(f"{r['name']}: config key {k} differs from {runs[0]['name']}; one data pass is not valid")
    if runs[0]["cfg"]["batch_size_valid"] != HIST_VALID_BATCH:
        sys.exit("batch_size_valid is not 256")

    losses, meta = score(runs, a.max_batches, a.batch, a.workers)
    style.use()
    from transformer_ee.utils import sampler as smpmod  # pylint: disable=C0415

    yt, st, yv, sv = meta["train"]["y"], meta["train"]["smp"], meta["valid"]["y"], meta["valid"]["smp"]
    bt, bv = bins_of(yt, st), bins_of(yv, sv)
    w08 = {"train": meta["r08_weighter"].getweight(yt, st), "valid": meta["r08_weighter"].getweight(yv, sv)}
    checks = {"per_event_vs_library_worst_rel": meta["worst_batch_rel"]}
    full = not a.max_batches
    if not np.allclose(w08["valid"], meta["valid"]["loader_w"][:, 1], rtol=1e-6):
        sys.exit("r08 weights differ from the valid loader's weight_block column")
    checks["r08_valid_weights_equal_loader"] = True

    summary, per_bin, logged_rows, group_rows, cross_rows, rate_checks = [], [], [], [], [], {}
    npz = {}
    for r in runs:
        name, scfg = r["name"], r["cfg"]["sampler"]
        dc = np.load(r["files"]["draw_counts.npz"])
        ntr = len(yt)
        if full and not (np.array_equal(dc["trueE"], yt) and np.array_equal(dc["sample"], st)):
            sys.exit(f"{name}: draw_counts rows are not the train rows in the same order")
        if not full and not np.array_equal(dc["trueE"][:ntr], yt):
            sys.exit(f"{name}: draw_counts rows misaligned")
        table = smpmod.fit_rates(dc["trueE"], dc["sample"], scfg)  # fitted on ALL train rows, as in training
        rt, rv = smpmod.rates_of(table, yt, st), smpmod.rates_of(table, yv, sv)
        if full:
            mw = smpmod.matched_weights(table, yv, sv)
            if r is runs[0] and not np.array_equal(mw, meta["valid"]["loader_w"][:, 0]):
                sys.exit("matched weights differ from the loader's")
            # the expected rates are the sampler's: per-cell mean draws over all epochs vs rate
            cnt = dc["counts"].astype(np.float64).mean(0)
            dev = []
            for b in np.unique(bt):
                m = bt == b
                exp = rt[m].mean()
                if exp * m.sum() * r["epochs"] > 1000:
                    dev.append(abs(cnt[m].mean() / exp - 1))
            rate_checks[name] = dict(max_rel_dev_cells_with_1000_expected_draws=float(max(dev)), n_cells=len(dev),
                                     draws_per_epoch=int(dc["counts"][0].sum()), expected_total=float(rt.sum()),
                                     valid_rows_with_zero_rate=int((rv == 0).sum()))
        for rule, e in r["ckpts"].items():
            L = losses[(name, e)]
            lt, lv = L["train"], L["valid"]
            npz[f"{r['short']}_ep{e:02d}_train"] = lt.astype(np.float32)
            npz[f"{r['short']}_ep{e:02d}_valid"] = lv.astype(np.float32)
            wsets = {"matched": (mean1(rt), mean1(rv)), "realized": (mean1(dc["counts"][e][:ntr].astype(np.float64)), None),
                     "r08": (mean1(w08["train"]), mean1(w08["valid"])),
                     "unweighted": (np.ones_like(lt), np.ones_like(lv))}
            for wn, (wt, wv) in wsets.items():
                st_ = wmean(lt, wt)
                row = dict(run=name, rule=rule, epoch=e, weighting=wn, L_train=st_["L"], se_train=st_["se"],
                           n_train=st_["n"], ess_train=st_["ess"])
                if wv is not None:
                    sv_ = wmean(lv, wv)
                    row.update(L_valid=sv_["L"], se_valid=sv_["se"], n_valid=sv_["n"], n_valid_w=sv_["n_w"],
                               ess_valid=sv_["ess"], gap=sv_["L"] - st_["L"])
                    row["se_gap"] = float(np.hypot(sv_["se"], st_["se"]))
                    row["z_gap"] = row["gap"] / row["se_gap"]
                    row["gap_rel"] = row["gap"] / st_["L"]
                else:
                    vm = wmean(lv, mean1(rv))  # realized train vs matched valid
                    row.update(L_valid=vm["L"], se_valid=vm["se"], n_valid=vm["n"], ess_valid=vm["ess"],
                               gap=vm["L"] - st_["L"], se_gap=float(np.hypot(vm["se"], st_["se"])))
                    row["z_gap"], row["gap_rel"] = row["gap"] / row["se_gap"], row["gap"] / st_["L"]
                summary.append(row)
                if wv is not None:
                    rows = bin_table(lt, wt, bt, lv, wv, bv, scfg)
                    for b in rows:
                        per_bin.append(dict(run=name, rule=rule, epoch=e, weighting=wn, **b))
                    for gname, f in GROUPS.items():
                        sel = [b for b in rows if f(b)]
                        g = sum(b["gap_contrib"] for b in sel)
                        group_rows.append(dict(run=name, rule=rule, epoch=e, weighting=wn, group=gname, n_bins=len(sel),
                                               share_valid=sum(b["share_valid"] for b in sel),
                                               gap_contrib=g, gap_lossdiff=sum(b["gap_lossdiff"] for b in sel),
                                               gap_composition=sum(b["gap_composition"] for b in sel),
                                               frac_of_gap=g / row["gap"] if row["gap"] else float("nan"),
                                               valid_var_share=sum(b["valid_var_share"] for b in sel)))
                    if wn == "matched" and rule == OFFICIAL:
                        fig_run(out, r, rows, row, e)
            # logged check
            lg = r["logged"][e]
            wv08 = w08["valid"]
            nb = int(np.ceil(len(lv) / HIST_VALID_BATCH))
            hist = float(np.mean([np.mean(wv08[i * 256:(i + 1) * 256] * lv[i * 256:(i + 1) * 256]) for i in range(nb)]))
            rec = dict(checkpoint=float(np.mean(mean1(rv) * lv)), unweighted=float(lv.mean()), weight_block=hist)
            for q in ("checkpoint", "unweighted", "weight_block"):
                logged_rows.append(dict(run=name, rule=rule, epoch=e, quantity=q, logged=lg[q], recomputed=rec[q],
                                        rel_diff=(rec[q] - lg[q]) / lg[q],
                                        reducer="event mean" if q != "weight_block" else "mean of 256-row batch means"))
            logged_rows.append(dict(run=name, rule=rule, epoch=e, quantity="train_loss (printed, 4 dp)",
                                    logged=lg.get("train_loss_printed"),
                                    recomputed=[s["L_train"] for s in summary if s["run"] == name and s["epoch"] == e
                                                and s["rule"] == rule and s["weighting"] == "realized"][0],
                                    rel_diff=None, reducer="NOT comparable: train mode, dropout, model updating"))
        # cross-scheme rows at the official pick
    for wn in ("r08", "unweighted"):
        ref = runs[0]
        e_ref = ref["ckpts"][OFFICIAL]
        w_v = mean1(w08["valid"]) if wn == "r08" else np.ones(len(yv))
        for r in runs:
            e = r["ckpts"][OFFICIAL]
            s = [x for x in summary if x["run"] == r["name"] and x["rule"] == OFFICIAL and x["weighting"] == wn][0]
            d = losses[(r["name"], e)]["valid"] - losses[(ref["name"], e_ref)]["valid"]
            pd_ = wmean(d, w_v)
            cross_rows.append(dict(run=r["name"], epoch=e, weighting=wn, L_train=s["L_train"], se_train=s["se_train"],
                                   L_valid=s["L_valid"], se_valid=s["se_valid"], gap=s["gap"], se_gap=s["se_gap"],
                                   ess_valid=s["ess_valid"], diff_valid_vs_A=pd_["L"], se_paired_diff_vs_A=pd_["se"]))
    fig_cross(out, cross_rows)

    # ---- write tables
    import csv  # pylint: disable=C0415

    def wcsv(name, rows):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    wcsv("summary.csv", summary)
    wcsv("per_bin.csv", per_bin)
    wcsv("logged_check.csv", logged_rows)
    wcsv("groups.csv", group_rows)
    wcsv("cross_scheme.csv", cross_rows)
    np.savez_compressed(os.path.join(out, "per_event_losses.npz"), train_trueE=yt, train_sample=st, valid_trueE=yv,
                        valid_sample=sv, **npz)

    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v  # noqa: E731
    js = dict(summary=[{k: clean(v) for k, v in s.items()} for s in summary],
              logged_check=[{k: clean(v) for k, v in s.items()} for s in logged_rows],
              groups=[{k: clean(v) for k, v in s.items()} for s in group_rows],
              cross_scheme=cross_rows, rate_checks=rate_checks, checks=checks, development_subset=not full,
              checkpoints={r["name"]: r["ckpts"] for r in runs}, sparse_n=SPARSE_N, high_e=HIGH_E)
    report.write_json(os.path.join(out, "summary.json"), js, sidecar=True)

    # ---- README
    md = [f"# Train vs validation loss gap, FHC balanced-sampler models (r11)", "",
          f"Made by `pcnumu/studies/20261125_sampler-train-valid-gap/train_valid_gap.py` at commit "
          f"`{version['commit']}` (tracked files dirty: {version['dirty']}); command and hashes in `provenance.json`.",
          "" if full else "**DEVELOPMENT SUBSET (--max-batches): numbers are not valid.**", "",
          "## Method", "", "```", __doc__.split("Outputs (")[0].strip(), "```", "",
          "## 1. Logged validation reproduction", "",
          report.table(["run", "pick", "epoch", "quantity", "logged", "recomputed", "rel. diff", "reducer"],
                       [[x["run"].replace("r11_sampler-", ""), x["rule"], x["epoch"], x["quantity"], fmt(x["logged"], 6),
                         fmt(x["recomputed"], 6), "—" if x["rel_diff"] is None else f"{x['rel_diff']:+.1e}", x["reducer"]]
                        for x in logged_rows]), "",
          "## 2. Own objective (matched): train vs validation", "",
          report.table(["run", "pick", "epoch", "train", "valid", "gap", "SE", "z", "gap/train", "valid ESS / N",
                        "train (realized draws)"],
                       [[s["run"].replace("r11_sampler-", ""), s["rule"], s["epoch"], fmt(s["L_train"]), fmt(s["L_valid"]),
                         f"{s['gap']:+.4f}", fmt(s["se_gap"]), f"{s['z_gap']:+.1f}", f"{100 * s['gap_rel']:+.1f}%",
                         f"{s['ess_valid']:.0f} / {s['n_valid']}",
                         fmt([x for x in summary if x["run"] == s["run"] and x["rule"] == s["rule"]
                              and x["weighting"] == "realized"][0]["L_train"])]
                        for s in summary if s["weighting"] == "matched"]), "",
          "## 3. Where the matched gap comes from (official pick)", "",
          report.table(["run", "group", "bins", "valid weight share", "gap contrib", "of which loss diff",
                        "of which composition", "fraction of gap", "share of valid variance"],
                       [[g["run"].replace("r11_sampler-", ""), g["group"], g["n_bins"], f"{g['share_valid']:.3f}",
                         f"{g['gap_contrib']:+.4f}", f"{g['gap_lossdiff']:+.4f}", f"{g['gap_composition']:+.4f}",
                         f"{100 * g['frac_of_gap']:.0f}%", f"{g['valid_var_share']:.2f}"]
                        for g in group_rows if g["weighting"] == "matched" and g["rule"] == OFFICIAL]), "",
          "### Largest bins by |gap contribution| (matched, official pick)", ""]
    for r in runs:
        rows = [b for b in per_bin if b["run"] == r["name"] and b["rule"] == OFFICIAL and b["weighting"] == "matched"]
        rows.sort(key=lambda b: -abs(b["gap_contrib"]))
        md += [f"**{r['name']}** (epoch {r['ckpts'][OFFICIAL]})", "",
               report.table(["sample", "E bin (GeV)", "n train", "n valid", "w share train", "w share valid",
                             "mean train", "mean valid ± SE", "contrib train", "contrib valid", "gap contrib",
                             "valid var share", "flags"],
                            [[b["sample"], f"{b['e_lo']:g}–{b['e_hi']:g}", b["n_train"], b["n_valid"],
                              f"{b['share_train']:.4f}", f"{b['share_valid']:.4f}", fmt(b["mean_train"]),
                              f"{fmt(b['mean_valid'])} ± {fmt(b['se_mean_valid'])}", fmt(b["contrib_train"]),
                              fmt(b["contrib_valid"]), f"{b['gap_contrib']:+.4f}", f"{b['valid_var_share']:.3f}",
                              ", ".join(f for f, on in (("SPARSE", b["sparse_valid"]), ("E>=5", b["high_energy"]),
                                                        ("above edge", b["above_edge"])) if on)]
                             for b in rows[:10]]), ""]
    sparse = [b for b in per_bin if b["run"] == runs[0]["name"] and b["rule"] == OFFICIAL and b["weighting"] == "matched"
              and b["sparse_valid"]]
    md += ["### Sparse validation bins (fewer than %d valid events; same events for every run)" % SPARSE_N, "",
           report.table(["sample", "E bin (GeV)", "n train", "n valid"] +
                        [f"valid w share {r['short']}" for r in runs],
                        [[b["sample"], f"{b['e_lo']:g}–{b['e_hi']:g}", b["n_train"], b["n_valid"]] +
                         [f"{[x for x in per_bin if x['run'] == r['name'] and x['rule'] == OFFICIAL and x['weighting'] == 'matched' and x['sample'] == b['sample'] and x['cell'] == b['cell']][0]['share_valid']:.4f}"
                          for r in runs] for b in sparse]), "",
           "## 4. Shared evaluation weights (cross-scheme, official picks)", "",
           report.table(["weighting", "run", "epoch", "train", "valid ± SE", "gap ± SE", "valid ESS",
                         "valid − A (paired) ± SE"],
                        [[c["weighting"], c["run"].replace("r11_sampler-", ""), c["epoch"], fmt(c["L_train"]),
                          f"{fmt(c['L_valid'])} ± {fmt(c['se_valid'])}", f"{c['gap']:+.4f} ± {fmt(c['se_gap'])}",
                          f"{c['ess_valid']:.0f}", f"{c['diff_valid_vs_A']:+.4f} ± {fmt(c['se_paired_diff_vs_A'])}"]
                         for c in cross_rows]), "",
           "## 5. Sampler rate check (draw_counts.npz vs expected rates)", "",
           "```", json.dumps(rate_checks, indent=1), "```", "",
           "Files: `summary.csv` (every run × pick × weighting), `per_bin.csv` (every bin), `groups.csv`, "
           "`logged_check.csv`, `cross_scheme.csv`, `per_event_losses.npz`, figures `gap_bins_*.png|pdf|txt`, "
           "`cross_scheme_shared_weights.*`.", ""]
    open(os.path.join(out, "README.md"), "w").write("\n".join(md))

    # ---- provenance
    inputs = {r["name"]: {k: dict(path=p, sha256=sha256_file(p)) for k, p in r["files"].items()} for r in runs}
    data_path = runs[0]["cfg"]["data_path"]
    manifest = data_path.replace(".csv", ".manifest.json")
    import torch  # pylint: disable=C0415
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO),
                command=" ".join([sys.executable, "-I"] + [os.path.relpath(os.path.abspath(sys.argv[0]), REPO)] + sys.argv[1:]),
                cwd=os.getcwd(), code=version, git_status_porcelain=status, code_hashes=code_hashes(__file__),
                started=started, finished=datetime.datetime.now().isoformat(timespec="seconds"),
                host=socket.gethostname(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                inputs=inputs, data=dict(path=data_path, sha256=sha256_file(data_path),
                                         manifest=manifest, manifest_sha256=sha256_file(manifest)),
                split_fingerprints={s: dict(sha256=meta[s]["fingerprint"], columns=meta[s]["fingerprint_columns"],
                                            rows=meta[s]["rows_total"], scored=int(len(meta[s]["y"])))
                                    for s in ("train", "valid")},
                test_fingerprint_checked=TEST_FP, development_subset=not full,
                outputs={f: sha256_file(os.path.join(out, f)) for f in sorted(os.listdir(out))
                         if os.path.isfile(os.path.join(out, f)) and f != "INCOMPLETE"})
    report.write_json(os.path.join(out, "provenance.json"), prov)
    os.remove(os.path.join(out, "INCOMPLETE"))
    print("done:", out)


if __name__ == "__main__":
    main()
