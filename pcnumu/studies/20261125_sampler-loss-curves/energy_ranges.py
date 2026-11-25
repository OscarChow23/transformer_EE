#!/usr/bin/env python
"""Fixed-checkpoint weighted train and validation loss per true-energy range, every epoch, FHC sampler models.

    python -I pcnumu/studies/20261125_sampler-loss-curves/energy_ranges.py \
        --src /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves \
        --out /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves-by-energy

No inference: reuses the per-event losses saved by loss_curves.py (per_event/<run>.npz: float32 losses of every
saved checkpoint on every train and valid event, file order, with true trueE and the run's expected sampler draws per
event per epoch). Their sha256 is checked against the source folder's provenance.json, and the all-energy curves are
checked against its per_epoch_losses.csv.

Ranges of true neutrino energy trueE (GeV): all, [0, 1), [1, 3), [3, 6), [6, 8), [8, inf). In each range and split the
loss is the weighted mean L = sum w l / sum w over the range's events, w = the run's expected draws per event per
epoch (for B2n 1 baseline + expected extra draws), the same definition on train and valid. Weight share = the range's
sum w / the split's sum w; the overall loss is sum over ranges of share x L. SE = sqrt(sum w^2 (l - L)^2) / sum w
(events independent, no seed variation); ESS = (sum w)^2 / sum w^2.

Rise attribution. The weights do not change between epochs, so the change of the overall valid loss between two
epochs splits exactly into per-range contributions share_v x (L_v(e2) - L_v(e1)), which sum to the overall change.
Done from the overall valid minimum to the last epoch, and from the selected checkpoint to the last epoch. Paired SEs
use per-event differences on the same events.

S2 high-energy slice (all four runs): sample 2 with 5.5 <= trueE < 8 GeV, same weights and definitions; its weight
share is of the whole split. Its contribution to the overall valid change since the selected checkpoint is
share_v x (L_v(e) - L_v(selected)) at every epoch, and it gets rows in rise_attribution.csv (a subset, not one of the
partition ranges, so its fraction is not additive with them).

Ccap10 S3 gap by energy: sample 3 only, the same energy ranges, shares within S3. The S3 gap (valid - train) splits
exactly into per-range contributions p_v L_v - p_t L_t = p_t (L_v - L_t) [loss difference] + (p_v - p_t) L_v
[composition: only from the per-event hash split's fluctuations]; contribution SE adds p_v SE_v and p_t SE_t in
quadrature (shares held fixed).

Outputs (refuses an existing --out): README.md, losses_by_energy.csv, rise_attribution.csv, s2_5p5to8.csv,
s3_gap_by_energy_Ccap10.csv, figures loss_by_energy_<run>, s2_5p5to8_all_samplers, s3_by_energy_Ccap10,
s3_gap_contrib_Ccap10 (.png|pdf|txt), provenance.json.
"""
import argparse
import csv
import datetime
import json
import os
import socket
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import epochs as ep_mod  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import GIT, code_hashes, code_version, parse_losses, sha256_file  # noqa: E402

R11 = "/data/nova/chow/pcnumu-runs/r11"
RUNS = ["r11_sampler-A", "r11_sampler-A-flat8", "r11_sampler-B2n", "r11_sampler-Ccap10"]
RANGES = [("all", 0.0, np.inf), ("<1 GeV", 0.0, 1.0), ("1-3 GeV", 1.0, 3.0), ("3-6 GeV", 3.0, 6.0),
          ("6-8 GeV", 6.0, 8.0), (">=8 GeV", 8.0, np.inf)]
LABEL = {"all": "All energies", "<1 GeV": r"$E_\nu^{\rm true} < 1$ GeV", "1-3 GeV": r"$1 \leq E_\nu^{\rm true} < 3$ GeV",
         "3-6 GeV": r"$3 \leq E_\nu^{\rm true} < 6$ GeV", "6-8 GeV": r"$6 \leq E_\nu^{\rm true} < 8$ GeV",
         ">=8 GeV": r"$E_\nu^{\rm true} \geq 8$ GeV"}
TOL = 1e-6  # all-energy curves vs the source table (float32 per-event storage)


def wstats(l, w):
    """l: (epochs, n), w: (n,) -> L, se per epoch; sum_w, ess."""
    sw = w.sum()
    L = (l * w).sum(1) / sw
    se = np.sqrt(((w ** 2) * (l - L[:, None]) ** 2).sum(1)) / sw
    return L, se, float(sw), float(sw ** 2 / (w ** 2).sum()) if sw > 0 else 0.0


def paired(l2, l1, w):
    d = l2 - l1
    sw = w.sum()
    D = float((w * d).sum() / sw)
    return D, float(np.sqrt((w ** 2 * (d - D) ** 2).sum()) / sw)


def fig_run(out, name, short, ep, res, logged, sel, n):
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = style.figure(ncols=3, nrows=2, size=(5.0, 3.9), sharex=True)
    for ax, (rn, _, _) in zip(axes.flat, RANGES):
        x = res[rn]
        ct, cv = style.SERIES[1]["color"], style.SERIES[2]["color"]
        if rn == "all":
            ax.plot(ep, logged, color=style.MUTED, ls="--", marker="o", ms=2.5, mfc="white",
                    label="Logged training loss (during training, dropout on)")
        ax.fill_between(ep, x["Lt"] - x["st"], x["Lt"] + x["st"], color=ct, alpha=0.25, lw=0)
        ax.plot(ep, x["Lt"], color=ct, marker="s", ms=2.5, label="Fixed-checkpoint weighted training loss (dropout off)")
        ax.fill_between(ep, x["Lv"] - x["sv"], x["Lv"] + x["sv"], color=cv, alpha=0.25, lw=0)
        ax.plot(ep, x["Lv"], color=cv, marker="^", ms=2.5,
                label="Fixed-checkpoint weighted validation loss (dropout off)")
        ax.axvline(sel, color=style.INK, ls=":", lw=1.1)
        ax.plot([sel], [x["Lv"][list(ep).index(sel)]], marker="*", ms=11, color=cv, mec=style.INK, ls="none",
                label=f"Selected checkpoint (epoch {sel})")
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))  # room for the tag above the curves
        style.labels(ax, "Epoch" if ax in axes[1] else None, "Weighted mean loss" if ax in axes[:, 0] else None)
        style.tag(ax, f"{LABEL[rn]}\nvalid N={x['nv']}, w share {x['pv']:.3f}", loc="upper right")
    from matplotlib.ticker import MaxNLocator  # pylint: disable=C0415
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(-0.5, ep[-1] + 0.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.17, hspace=0.12, wspace=0.22)
    style.header(axes[0, 0], f"FHC · sampler {short}")
    cap = (f"{name} (FHC), every saved checkpoint (epochs 0-{ep[-1]}). Panels: all events, then true neutrino "
           f"energy ranges [0,1), [1,3), [3,6), [6,8), [8,inf) GeV. Blue/red: weighted mean per-event loss "
           f"(0.5 MAPE trueE + 0.5 MAPE trueLepE) of each fixed checkpoint, evaluated afterwards with dropout off on "
           f"every event of the full train split (N={n['train']}) and valid split (N={n['valid']}); weights = the "
           f"run's expected sampler draws per event per epoch on both splits, normalised by the sum of weights "
           f"within each range; bands = statistical SE (events independent, no training-seed variation). Each panel "
           f"tag gives the range's number of valid events and its share of the valid weight; a range's contribution "
           f"to the all-energy loss is share x loss, so ranges with small shares barely move the overall curve. "
           f"Dashed grey (all-energy panel only): train.log's per-epoch train_loss, measured during training with "
           f"dropout on, on sampled draws, while the parameters changed. Star and dotted line: the selected "
           f"checkpoint (lowest 5-epoch centred moving average of matched validation loss). Matched weights differ "
           f"per trial: do not compare values across trials or with r08. Y axes differ between panels.")
    style.save(fig, out, f"loss_by_energy_{short}", caption=cap)
    plt.close("all")


def curves(ax, ep, x, sel, logged=None):
    ct, cv = style.SERIES[1]["color"], style.SERIES[2]["color"]
    if logged is not None:
        ax.plot(ep, logged, color=style.MUTED, ls="--", marker="o", ms=2.5, mfc="white",
                label="Logged training loss (during training, dropout on)")
    ax.fill_between(ep, x["Lt"] - x["st"], x["Lt"] + x["st"], color=ct, alpha=0.25, lw=0)
    ax.plot(ep, x["Lt"], color=ct, marker="s", ms=2.5, label="Fixed-checkpoint weighted training loss (dropout off)")
    ax.fill_between(ep, x["Lv"] - x["sv"], x["Lv"] + x["sv"], color=cv, alpha=0.25, lw=0)
    ax.plot(ep, x["Lv"], color=cv, marker="^", ms=2.5, label="Fixed-checkpoint weighted validation loss (dropout off)")
    mark(ax, ep, x["Lv"], sel)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))


def mark(ax, ep, y, sel):
    ax.axvline(sel, color=style.INK, ls=":", lw=1.1)
    ax.plot([sel], [y[list(ep).index(sel)]], marker="*", ms=11, color=style.SERIES[2]["color"], mec=style.INK,
            ls="none", label=f"Selected checkpoint")


def epoch_axes(axes, ep_max):
    from matplotlib.ticker import MaxNLocator  # pylint: disable=C0415
    for ax in np.ravel(axes):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(-0.5, ep_max + 0.5)


def fig_s2(out, s2):
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = style.figure(ncols=len(s2), nrows=2, size=(4.2, 3.6))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for j, x in enumerate(s2):
        ax = axes[0, j]
        curves(ax, x["ep"], x, x["sel"])
        style.labels(ax, None, "Weighted mean loss" if j == 0 else None)
        style.tag(ax, f"{x['short']}: S2, 5.5-8 GeV\nvalid N={x['nv']}, w share {x['pv']:.4f}", loc="upper right")
        ax = axes[1, j]
        ax.axhline(0, color=style.MUTED, lw=0.8)
        ax.fill_between(x["ep"], x["dall"] - x["sdall"], x["dall"] + x["sdall"], color=style.INK, alpha=0.15, lw=0)
        ax.plot(x["ep"], x["dall"], color=style.INK, marker="o", ms=2.5,
                label="Overall validation change since selected")
        ax.fill_between(x["ep"], x["c"] - x["sc"], x["c"] + x["sc"], color=style.SERIES[2]["color"], alpha=0.25, lw=0)
        ax.plot(x["ep"], x["c"], color=style.SERIES[2]["color"], marker="^", ms=2.5,
                label="S2 5.5-8 GeV contribution (share x change)")
        ax.axvline(x["sel"], color=style.INK, ls=":", lw=1.1)
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ + 0.3 * (hi_ - lo_))
        style.labels(ax, "Epoch", "Change in validation loss" if j == 0 else None)
        epoch_axes(axes[:, j], x["ep"][-1])
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.2, hspace=0.15, wspace=0.25)
    style.header(axes[0, 0], "FHC · S2, 5.5 ≤ true E < 8 GeV")
    cap = ("Sample 2 (peripheral, muon contained) events with true neutrino energy 5.5-8 GeV, every saved checkpoint of "
           "the four FHC sampler models (columns). Top: weighted mean per-event loss (0.5 MAPE trueE + 0.5 MAPE "
           "trueLepE) of each fixed checkpoint, evaluated afterwards with dropout off, on this slice's train (blue) "
           "and valid (red) events; weights = the run's expected sampler draws per event per epoch, normalised within "
           "the slice; bands = statistical SE (events independent, no training-seed variation). Tags give the "
           "slice's valid events and its share of the run's total valid weight. Bottom: change of the overall "
           "(all-event) validation loss since the selected checkpoint (black) and this slice's part of it, share x "
           "(slice loss - slice loss at the selected checkpoint) (red); paired SEs on the same events. Star / dotted "
           "line: selected checkpoint. Weights differ per trial: compare shapes within a column, not values across "
           "columns.")
    style.save(fig, out, "s2_5p5to8_all_samplers", caption=cap)
    plt.close("all")


def fig_s3(out, name, ep, s3, sel, gaprows):
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = style.figure(ncols=3, nrows=2, size=(5.0, 3.9), sharex=True)
    for ax, (rn, _, _) in zip(axes.flat, RANGES):
        x = s3[rn]
        curves(ax, ep, x, sel)
        style.labels(ax, "Epoch" if ax in axes[1] else None, "Weighted mean loss" if ax in axes[:, 0] else None)
        style.tag(ax, f"S3 · {LABEL[rn]}\nvalid N={x['nv']}, S3 w share {x['pv']:.3f}", loc="upper right")
    epoch_axes(axes, ep[-1])
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.14, hspace=0.12, wspace=0.22)
    style.header(axes[0, 0], "FHC · sampler Ccap10 · S3 only")
    cap = (f"{name} (FHC), sample 3 (peripheral, muon uncontained) only, every saved checkpoint. Panels: all S3 "
           f"events, then true-energy ranges [0,1), [1,3), [3,6), [6,8), [8,inf) GeV. Weighted mean per-event loss of "
           f"each fixed checkpoint (dropout off) on S3 train (blue) and valid (red) events, weights = Ccap10's expected "
           f"draws per event per epoch, normalised within each panel's events; bands = statistical SE (no seed "
           f"variation). Tags give valid events and the range's share of S3 valid weight. Star / dotted line: selected "
           f"checkpoint. Y axes differ between panels.")
    style.save(fig, out, "s3_by_energy_Ccap10", caption=cap)
    fig, ax = style.figure(size=(7.2, 5.0))
    tot = np.array([g["gap_S3"] for g in gaprows if g["range"] == RANGES[1][0]])
    ax.axhline(0, color=style.MUTED, lw=0.8)
    ax.plot(ep, tot, color=style.INK, marker="o", ms=3, label="S3 gap (valid - train), all energies")
    for k, (rn, _, _) in enumerate(RANGES[1:]):
        c = np.array([g["gap_contrib"] for g in gaprows if g["range"] == rn])
        sc = np.array([g["gap_contrib_se"] for g in gaprows if g["range"] == rn])
        col = style.BARS[k % len(style.BARS)] if k < len(style.BARS) else style.MUTED
        ax.fill_between(ep, c - sc, c + sc, color=col, alpha=0.2, lw=0)
        ax.plot(ep, c, color=col, ls=style.SERIES[(k + 1) % len(style.SERIES)]["ls"],
                marker=style.SERIES[(k + 1) % len(style.SERIES)]["marker"], ms=3, label=f"{LABEL[rn]} contribution")
    ax.axvline(sel, color=style.INK, ls=":", lw=1.1, label="Selected checkpoint")
    style.labels(ax, "Epoch", "Contribution to S3 gap")
    epoch_axes(ax, ep[-1])
    style.tag(ax, "FHC · Ccap10 · S3", loc="upper left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.34)
    cap = (f"{name} (FHC), sample 3 only: the gap between fixed-checkpoint weighted validation and training loss "
           f"(black) and each true-energy range's contribution p_v L_v - p_t L_t (coloured; shares p within S3, "
           f"weights = Ccap10's expected draws per event per epoch). Contributions sum exactly to the black curve. "
           f"Bands: statistical SE of each contribution with shares held fixed (no seed variation). Dotted line: "
           f"selected checkpoint. Split of each contribution into loss difference and composition is in "
           f"s3_gap_by_energy_Ccap10.csv.")
    style.save(fig, out, "s3_gap_contrib_Ccap10", caption=cap)
    plt.close("all")


def main():  # pylint: disable=R0914, R0915
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--allow-dev", action="store_true", help="development only: accept a development-subset source")
    a = ap.parse_args()
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    if os.path.exists(os.path.join(src, "INCOMPLETE")) or not os.path.isfile(os.path.join(src, "provenance.json")):
        sys.exit("source study is incomplete")
    sprov = json.load(open(os.path.join(src, "provenance.json")))
    ssum = json.load(open(os.path.join(src, "summary.json")))
    if not a.allow_dev and (sprov.get("development_subset") or a.runs != RUNS or not (
            ssum["checks"]["logged_reproduced_within_tol"] and ssum["checks"]["prior_reproduced_within_tol"])):
        sys.exit("source study is a development subset or failed its reproduction checks")
    os.makedirs(out, exist_ok=False)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    version = code_version()
    git = GIT if os.path.exists(GIT) else "git"
    status = subprocess.run([git, "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout
    table = list(csv.DictReader(open(os.path.join(src, "per_epoch_losses.csv"))))
    style.use()

    rows, rise, worst, inputs, s2, s2rows, s3_out = [], [], 0.0, {}, [], [], []
    for name in a.runs:
        short = name.replace("r11_sampler-", "")
        rel = f"per_event/{short}.npz"
        p = os.path.join(src, rel)
        h = sha256_file(p)
        if sprov["outputs"].get(rel) != h:
            sys.exit(f"{rel}: sha256 differs from the source provenance")
        inputs[rel] = dict(path=p, sha256=h)
        z = np.load(p)
        ep = z["epochs"]
        run_dir = os.path.join(R11, name, "fhc")
        picks = json.load(open(os.path.join(run_dir, "picks", "picks.json")))
        sel = picks["picks"]["smoothed"]["epoch"]
        tl, ns = parse_losses(os.path.join(run_dir, "train.log"))
        if ns != 1 or [t[0] for t in tl][:len(ep)] != list(ep) or (len(tl) != len(ep) and not a.allow_dev):
            sys.exit(f"{name}: train.log epochs differ from the scored checkpoints")
        logged = np.array([t[1] for t in tl])[:len(ep)]
        if sel not in ep:  # development subsets only
            sel = int(ep[-1])
        inputs[f"{name}/picks.json"] = dict(path=os.path.join(run_dir, "picks", "picks.json"),
                                            sha256=sha256_file(os.path.join(run_dir, "picks", "picks.json")))
        inputs[f"{name}/train.log"] = dict(path=os.path.join(run_dir, "train.log"),
                                           sha256=sha256_file(os.path.join(run_dir, "train.log")))
        lt, lv = z["train"].astype(np.float64), z["valid"].astype(np.float64)
        wt, wv = z["train_rate"], z["valid_rate"]
        yt, yv = z["train_trueE"], z["valid_trueE"]
        n = dict(train=len(yt), valid=len(yv))
        res = {}
        for rn, lo, hi in RANGES:
            mt, mv = (yt >= lo) & (yt < hi), (yv >= lo) & (yv < hi)
            Lt, st, swt, esst = wstats(lt[:, mt], wt[mt])
            Lv, sv, swv, essv = wstats(lv[:, mv], wv[mv])
            res[rn] = dict(Lt=Lt, st=st, Lv=Lv, sv=sv, nt=int(mt.sum()), nv=int(mv.sum()), pt=swt / wt.sum(),
                           pv=swv / wv.sum(), esst=esst, essv=essv, mt=mt, mv=mv)
            for i, e in enumerate(ep):
                rows.append(dict(run=name, epoch=int(e), selected=bool(e == sel), range=rn, e_lo=lo, e_hi=hi,
                                 n_train=int(mt.sum()), n_valid=int(mv.sum()), sumw_train=swt, sumw_valid=swv,
                                 weight_share_train=res[rn]["pt"], weight_share_valid=res[rn]["pv"],
                                 L_train=float(Lt[i]), se_train=float(st[i]), L_valid=float(Lv[i]),
                                 se_valid=float(sv[i]), gap=float(Lv[i] - Lt[i]), ess_train=esst, ess_valid=essv,
                                 logged_train_loss=float(logged[i]) if rn == "all" else None))
        # all-energy curves must equal the source table; ranges must add up to the overall loss
        ref = {int(x["epoch"]): x for x in table if x["run"] == name}
        for i, e in enumerate(ep):
            for k, key in (("Lt", "fixed_train"), ("Lv", "fixed_valid")):
                worst = max(worst, abs(res["all"][k][i] / float(ref[int(e)][key]) - 1))
            for k, pk in (("Lt", "pt"), ("Lv", "pv")):
                tot = sum(res[rn][pk] * res[rn][k][i] for rn, _, _ in RANGES[1:])
                if abs(tot / res["all"][k][i] - 1) > 1e-10:
                    sys.exit(f"{name}: ranges do not add up to the overall loss")
        # rise attribution
        Lall = res["all"]["Lv"]
        imin, last = int(np.argmin(Lall)), len(ep) - 1
        for label, i1 in (("valid minimum -> last", imin), ("selected -> last", list(ep).index(sel))):
            Dall, sDall = paired(lv[last], lv[i1], wv)
            Dtr, sDtr = paired(lt[last], lt[i1], wt)
            for rn, _, _ in RANGES[1:]:
                x = res[rn]
                d, sd = paired(lv[last][x["mv"]], lv[i1][x["mv"]], wv[x["mv"]])
                dtr, sdtr = paired(lt[last][x["mt"]], lt[i1][x["mt"]], wt[x["mt"]])
                rise.append(dict(run=name, comparison=label, epoch_from=int(ep[i1]), epoch_to=int(ep[last]),
                                 overall_valid_change=Dall, overall_valid_change_se=sDall,
                                 overall_train_change=Dtr, overall_train_change_se=sDtr, range=rn,
                                 n_valid=x["nv"], weight_share_valid=x["pv"], ess_valid=x["essv"],
                                 L_valid_from=float(x["Lv"][i1]), L_valid_to=float(x["Lv"][last]),
                                 range_valid_change=d, range_valid_change_se=sd,
                                 contribution=x["pv"] * d, contribution_se=x["pv"] * sd,
                                 fraction_of_overall_change=x["pv"] * d / Dall if Dall else float("nan"),
                                 range_train_change=dtr, range_train_change_se=sdtr))
        fig_run(out, name, short, ep, res, logged, sel, n)
        st_, sv_ = z["train_sample"], z["valid_sample"]
        isel = list(ep).index(sel)
        # ---- S2 5.5-8 GeV slice
        mt = (st_ == 2) & (yt >= 5.5) & (yt < 8.0)
        mv = (sv_ == 2) & (yv >= 5.5) & (yv < 8.0)
        Lt, st2, swt, _ = wstats(lt[:, mt], wt[mt])
        Lv, sv2, swv, essv = wstats(lv[:, mv], wv[mv])
        pv, pt = swv / wv.sum(), swt / wt.sum()
        dsl, sdsl, _, _ = wstats(lv[:, mv] - lv[isel, mv], wv[mv])  # slice change since selected, paired
        dall, sdall, _, _ = wstats(lv - lv[isel], wv)
        x2 = dict(short=short, ep=ep, sel=sel, Lt=Lt, st=st2, Lv=Lv, sv=sv2, nt=int(mt.sum()), nv=int(mv.sum()),
                  pv=pv, pt=pt, essv=essv, c=pv * dsl, sc=pv * sdsl, dall=dall, sdall=sdall)
        s2.append(x2)
        for i, e in enumerate(ep):
            s2rows.append(dict(run=name, epoch=int(e), selected=bool(e == sel), n_train=x2["nt"], n_valid=x2["nv"],
                               weight_share_train=pt, weight_share_valid=pv, ess_valid=essv,
                               L_train=float(Lt[i]), se_train=float(st2[i]), L_valid=float(Lv[i]),
                               se_valid=float(sv2[i]), gap=float(Lv[i] - Lt[i]),
                               overall_valid_change_since_selected=float(dall[i]),
                               overall_valid_change_since_selected_se=float(sdall[i]),
                               slice_contribution_since_selected=float(pv * dsl[i]),
                               slice_contribution_since_selected_se=float(pv * sdsl[i])))
        for label, i1 in (("valid minimum -> last", imin), ("selected -> last", isel)):
            Dall, sDall = paired(lv[last], lv[i1], wv)
            Dtr, sDtr = paired(lt[last], lt[i1], wt)
            d, sd = paired(lv[last][mv], lv[i1][mv], wv[mv])
            dtr, sdtr = paired(lt[last][mt], lt[i1][mt], wt[mt])
            rise.append(dict(run=name, comparison=label, epoch_from=int(ep[i1]), epoch_to=int(ep[last]),
                             overall_valid_change=Dall, overall_valid_change_se=sDall,
                             overall_train_change=Dtr, overall_train_change_se=sDtr, range="S2 5.5-8 GeV (subset)",
                             n_valid=x2["nv"], weight_share_valid=pv, ess_valid=essv,
                             L_valid_from=float(Lv[i1]), L_valid_to=float(Lv[last]),
                             range_valid_change=d, range_valid_change_se=sd,
                             contribution=pv * d, contribution_se=pv * sd,
                             fraction_of_overall_change=pv * d / Dall if Dall else float("nan"),
                             range_train_change=dtr, range_train_change_se=sdtr))
        # ---- Ccap10: S3 gap by energy
        if short == "Ccap10":
            s3, gaprows = {}, []
            S3t, S3v = st_ == 3, sv_ == 3
            for rn, lo, hi in RANGES:
                mt3, mv3 = S3t & (yt >= lo) & (yt < hi), S3v & (yv >= lo) & (yv < hi)
                Lt3, st3, swt3, _ = wstats(lt[:, mt3], wt[mt3])
                Lv3, sv3, swv3, essv3 = wstats(lv[:, mv3], wv[mv3])
                s3[rn] = dict(Lt=Lt3, st=st3, Lv=Lv3, sv=sv3, nt=int(mt3.sum()), nv=int(mv3.sum()),
                              pt=swt3 / wt[S3t].sum(), pv=swv3 / wv[S3v].sum(), essv=essv3)
            gap_all = s3["all"]["Lv"] - s3["all"]["Lt"]
            for rn, lo, hi in RANGES[1:]:
                x = s3[rn]
                for i, e in enumerate(ep):
                    c = x["pv"] * x["Lv"][i] - x["pt"] * x["Lt"][i]
                    gaprows.append(dict(run=name, epoch=int(e), selected=bool(e == sel), range=rn, e_lo=lo, e_hi=hi,
                                        n_train=x["nt"], n_valid=x["nv"], share_train_S3=x["pt"],
                                        share_valid_S3=x["pv"], ess_valid=x["essv"], L_train=float(x["Lt"][i]),
                                        se_train=float(x["st"][i]), L_valid=float(x["Lv"][i]),
                                        se_valid=float(x["sv"][i]), range_gap=float(x["Lv"][i] - x["Lt"][i]),
                                        gap_contrib=float(c),
                                        gap_contrib_se=float(np.hypot(x["pv"] * x["sv"][i], x["pt"] * x["st"][i])),
                                        gap_lossdiff=float(x["pt"] * (x["Lv"][i] - x["Lt"][i])),
                                        gap_composition=float((x["pv"] - x["pt"]) * x["Lv"][i]),
                                        gap_S3=float(gap_all[i]),
                                        fraction_of_S3_gap=float(c / gap_all[i]) if gap_all[i] else float("nan"),
                                        S3_L_train=float(s3["all"]["Lt"][i]), S3_L_valid=float(s3["all"]["Lv"][i])))
                tot = [sum(g["gap_contrib"] for g in gaprows if g["epoch"] == int(e)) for e in ep]
            if not np.allclose(tot, gap_all, rtol=1e-9, atol=1e-12):
                sys.exit("S3 gap contributions do not add up")
            fig_s3(out, name, ep, s3, sel, gaprows)
            s3_out = gaprows

    def wcsv(fn, rs):
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    wcsv("losses_by_energy.csv", rows)
    wcsv("rise_attribution.csv", rise)
    wcsv("s2_5p5to8.csv", s2rows)
    if s3_out:
        wcsv("s3_gap_by_energy_Ccap10.csv", s3_out)
    fig_s2(out, s2)
    if worst > TOL:
        sys.exit(f"all-energy curves differ from the source table by {worst:.1e}")

    md = ["# Fixed-checkpoint loss by true-energy range, FHC balanced-sampler models (r11)", "",
          f"Made by `pcnumu/studies/20261125_sampler-loss-curves/energy_ranges.py` at commit `{version['commit']}` "
          f"(tracked files dirty: {version['dirty']}) from the per-event losses of `{src}` (no new inference).", "",
          "**DEVELOPMENT SOURCE: numbers are not valid.**" if a.allow_dev else "", "",
          "Fixed-checkpoint evaluation: each saved checkpoint scored afterwards, frozen, dropout off, every event of "
          "both splits once. The logged training loss (all-energy panel) was measured during training with dropout "
          "on. Matched weights differ per trial: compare within a trial only.", "",
          "## Method", "", "```", __doc__.split("Outputs (")[0].strip(), "```", "",
          f"All-energy curves equal the source `per_epoch_losses.csv` to {worst:.1e} (relative); ranges add up to "
          "the overall loss at every epoch.", "",
          "## Rise attribution (validation)", "",
          report.table(["run", "comparison", "epochs", "overall valid change ± SE", "overall train change ± SE",
                        "range", "valid N", "valid w share", "range valid change ± SE", "contribution ± SE",
                        "fraction", "range train change"],
                       [[r["run"].replace("r11_sampler-", ""), r["comparison"], f"{r['epoch_from']}→{r['epoch_to']}",
                         f"{r['overall_valid_change']:+.4f} ± {r['overall_valid_change_se']:.4f}",
                         f"{r['overall_train_change']:+.4f} ± {r['overall_train_change_se']:.4f}", r["range"],
                         r["n_valid"], f"{r['weight_share_valid']:.3f}",
                         f"{r['range_valid_change']:+.4f} ± {r['range_valid_change_se']:.4f}",
                         f"{r['contribution']:+.4f} ± {r['contribution_se']:.4f}",
                         f"{100 * r['fraction_of_overall_change']:+.0f}%", f"{r['range_train_change']:+.4f}"]
                        for r in rise]), "",
          "## S2, 5.5-8 GeV (all samplers)", "",
          report.table(["run", "train N", "valid N", "valid w share", "valid ESS", "selected", "train sel → last",
                        "valid sel → last", "contribution sel→last ± SE", "overall valid change sel→last ± SE",
                        "contribution min→last ± SE", "overall valid change min→last"],
                       [[x["short"], x["nt"], x["nv"], f"{x['pv']:.4f}", f"{x['essv']:.0f}", x["sel"],
                         f"{x['Lt'][list(x['ep']).index(x['sel'])]:.4f} → {x['Lt'][-1]:.4f}",
                         f"{x['Lv'][list(x['ep']).index(x['sel'])]:.4f} → {x['Lv'][-1]:.4f}",
                         f"{x['c'][-1]:+.4f} ± {x['sc'][-1]:.4f}", f"{x['dall'][-1]:+.4f} ± {x['sdall'][-1]:.4f}",
                         *[f"{r['contribution']:+.4f} ± {r['contribution_se']:.4f}"
                           for r in rise if r["run"].endswith(x["short"]) and r["range"].startswith("S2")
                           and r["comparison"].startswith("valid min")],
                         *[f"{r['overall_valid_change']:+.4f}" for r in rise if r["run"].endswith(x["short"])
                           and r["range"].startswith("S2") and r["comparison"].startswith("valid min")]]
                        for x in s2]), "",
          "## Ccap10: S3 gap by energy range (selected and last epoch)", "",
          report.table(["epoch", "range", "train N", "valid N", "S3 w share train / valid", "train", "valid ± SE",
                        "contribution ± SE", "of which loss diff", "of which composition", "fraction of S3 gap",
                        "S3 gap"],
                       [[f"{g['epoch']}{' *' if g['selected'] else ''}", g["range"], g["n_train"], g["n_valid"],
                         f"{g['share_train_S3']:.3f} / {g['share_valid_S3']:.3f}", f"{g['L_train']:.4f}",
                         f"{g['L_valid']:.4f} ± {g['se_valid']:.4f}",
                         f"{g['gap_contrib']:+.4f} ± {g['gap_contrib_se']:.4f}", f"{g['gap_lossdiff']:+.4f}",
                         f"{g['gap_composition']:+.4f}", f"{100 * g['fraction_of_S3_gap']:+.0f}%", f"{g['gap_S3']:+.4f}"]
                        for g in s3_out if g["selected"] or g["epoch"] == max(x["epoch"] for x in s3_out)])
          if s3_out else "(Ccap10 not in this run)", "",
          "Figures: `s2_5p5to8_all_samplers.png`, `s3_by_energy_Ccap10.png`, `s3_gap_contrib_Ccap10.png`, " + ", ".join(f"`loss_by_energy_{n.replace('r11_sampler-', '')}.png`" for n in a.runs), ""]
    open(os.path.join(out, "README.md"), "w").write("\n".join(md))
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO),
                command=" ".join([sys.executable, "-I", os.path.relpath(os.path.abspath(sys.argv[0]), REPO)] +
                                 sys.argv[1:]),
                cwd=os.getcwd(), code=version, git_status_porcelain=status, code_hashes=code_hashes(__file__),
                started=started, finished=datetime.datetime.now().isoformat(timespec="seconds"),
                host=socket.gethostname(), source_study=src,
                source_provenance_sha256=sha256_file(os.path.join(src, "provenance.json")), inputs=inputs,
                all_energy_vs_source_max_rel=worst, ranges=[[r, lo, None if np.isinf(hi) else hi] for r, lo, hi in RANGES])
    prov["outputs"] = {f: sha256_file(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    report.write_json(os.path.join(out, "provenance.json"), prov)
    print("done:", out)


if __name__ == "__main__":
    main()
