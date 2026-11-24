"""Run-to-run spread of r10_cos-flipgreen (early stopping on) over seeds 1-4: test metrics, stopping, event level.

    python -I pcnumu/studies/20261124_flipgreen-seed-spread/seed_spread.py --out /data/nova/chow/pcnumu-analysis/studies/20261124_flipgreen-seed-spread

Plan r08-comparisons-20261119 section 2 (stage 2: run-to-run stability is arm 1's purpose). Four trainings that differ only
in seed (initial weights and batch order): r10_cos-flipgreen (seed 1, job 148), -seed2/3/4 (jobs 157-159). For each run:
the model folder named by its saved scorecard, test predictions via core.data.load_test_predictions (fingerprint checked
against the scorecard). Reported:
  - test metrics per sample (1, 2, 3, all) in true-trueE windows 0.5-6 (headline), 1-3 and 3-6 GeV: trueE and trueLepE
    bias and resolution (core.metrics.stats), ellipse fraction (frozen axes), and each sample's peak pull;
    spread = sample sd over the 4 seeds, next to the r07-r07d noise floor (20261120_noise-floor-1to3: constant LR, r07
    weighting, unseeded) as the ratio sd(seeds) / sd(r07);
  - training: epochs run, early-stop epoch, best epoch, best validation loss, the LR at the best and stop epochs, and the
    late validation jitter (sd of the epoch-to-epoch relative change over the 5 epochs before the stop);
  - event level: per test event, the sd over seeds of the trueE relative error, at 1-3 GeV per sample (how much the four
    models disagree on the same event), and the mean pairwise correlation of the seeds' errors.
Plots: validation-loss curves with the LR and best/stop markers; per-seed resolution and bias with the r07 spread; the
resolution and bias against true energy per seed; the per-event disagreement distribution.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import metrics, report, style  # noqa: E402
from pcnumu.core.data import (code_hashes, code_version, load_test_predictions, parse_losses,  # noqa: E402
                              scorecard_of, sha256_file)
from transformer_ee.train.scheduler import lr_factor  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs/r10"
RUNS = {1: "r10_cos-flipgreen", 2: "r10_cos-flipgreen-seed2", 3: "r10_cos-flipgreen-seed3", 4: "r10_cos-flipgreen-seed4"}
FLOOR = "/data/nova/chow/pcnumu-analysis/studies/20261120_noise-floor-1to3/summary.json"
WINDOWS = [(0.5, 6.0), (1.0, 3.0), (3.0, 6.0)]
SAMPLES = ["1", "2", "3", "all"]
EDGES = np.arange(0.5, 6.01, 0.5)


def run_metrics(smp, true, pred, fp):
    ax = metrics.ellipse_axes(fp)
    tE, tL = true["trueE"], true["trueLepE"]
    rE, rL = metrics.relative_error(pred["trueE"], tE), metrics.relative_error(pred["trueLepE"], tL)
    out = {}
    for k in SAMPLES:
        m = metrics.sample_mask(smp, k)
        for lo, hi in WINDOWS:
            w = m & (tE >= lo) & (tE < hi)
            sE, sL = metrics.stats(rE[w]), metrics.stats(rL[w])
            tag = f"S{k} {lo:g}-{hi:g}"
            out[f"{tag} trueE res"], out[f"{tag} trueE bias"] = 100 * sE["res"], 100 * sE["bias"]
            out[f"{tag} trueLepE res"], out[f"{tag} trueLepE bias"] = 100 * sL["res"], 100 * sL["bias"]
            out[f"{tag} ellipse"] = 100 * float(np.mean(metrics.inside_ellipse(100 * rE[w], 100 * rL[w],
                                                                               ax["a_percent"], ax["b_percent"])))
        if k != "all":
            out[f"S{k} peak pull"] = metrics.peak_measures(tE[m], pred["trueE"][m])["peak_pull"]
    return out, rE


def training(run_dir, cfg, meta):
    """Stopping facts from train.log (last session) and checkpoint_metadata.json."""
    losses, _ = parse_losses(os.path.join(run_dir, "train.log"))
    ep, tr, va = (np.array(c, float) for c in zip(*losses))
    es, best = meta["early_stopping"], meta["best_model"]
    stop = es["triggered_epoch"]
    lr = lambda e: cfg["optimizer"]["kwargs"]["lr"] * lr_factor(cfg["lr_scheduler"], e + 1)  # LR at the end of epoch e
    rel = np.diff(va[max(0, stop - 5):stop + 1]) / va[max(0, stop - 5):stop]
    return dict(epochs_run=int(ep.size), stop_epoch=stop, best_epoch=best["epoch"],
                best_valid_loss=best["validation_loss"], lr_at_best=lr(best["epoch"]), lr_at_stop=lr(stop),
                late_jitter_pct=float(100 * np.std(rel, ddof=1)), train=tr.tolist(), valid=va.tolist())


def plot_curves(tr, cfg, out):
    style.use()
    fig, ax = style.figure(size=(7.2, 4.8))
    ax2 = ax.twinx()
    t = np.linspace(0, 30, 301)
    ax2.plot(t, [1e4 * cfg["optimizer"]["kwargs"]["lr"] * lr_factor(cfg["lr_scheduler"], x) for x in t],
             color=style.MUTED, lw=1, ls=":")
    ax2.set_ylabel(r"learning rate ($10^{-4}$)", color=style.MUTED)
    for j, (s, f) in enumerate(sorted(tr.items())):
        st = style.SERIES[j]
        e = np.arange(len(f["valid"]))
        ax.plot(e, f["valid"], color=st["color"], ls=st["ls"], lw=1.5, label=f"seed {s}: best {f['best_epoch']}, "
                f"stop {f['stop_epoch']}")
        ax.plot(f["best_epoch"], f["valid"][f["best_epoch"]], marker="o", color=st["color"], ms=7)
        ax.plot(f["stop_epoch"], f["valid"][f["stop_epoch"]], marker="x", color=st["color"], ms=8, mew=2)
    ax.set_ylim(0.0775, 0.0860)
    style.labels(ax, "Epoch (zero-based)", "Validation loss (r08 weights)")
    ax.legend(loc="upper right", fontsize=10)
    style.tag(ax, "FHC, r10_cos-flipgreen, seeds 1-4\no best epoch, x early stop", loc="lower left")
    style.save(fig, out, "valid_loss_by_seed", caption="""
Validation loss (r08 per-sample weights, 4-decimal train.log values) per epoch for r10_cos-flipgreen at seeds 1-4,
identical except for the seed. Circles: best (saved) epoch; crosses: the epoch where r08's early-stopping rule (window
5, 0.1%) fired. Dotted grey, right axis: the flipped-green learning rate 1e-4 - 9e-5 cos(2 pi t / 25), which peaks at
epoch 12.5 and is falling again where all four runs stopped. The y axis is cut at 0.086 to show the late epochs.""")


def plot_metrics(per_seed, floor, out):
    fig, axes = style.figure(2, 2, size=(6.0, 4.0))
    for row, kind in enumerate(("res", "bias")):
        for col, (lo, hi) in enumerate([(1.0, 3.0), (3.0, 6.0)]):
            ax = axes[row][col]
            for i, k in enumerate(["1", "2", "3"]):
                key = f"S{k} {lo:g}-{hi:g} trueE {kind}"
                v = np.array([per_seed[s][key] for s in sorted(per_seed)])
                x = i + np.linspace(-0.15, 0.15, v.size)
                ax.plot(x, v - v.mean(), **{**style.line(k), "ls": "none", "ms": 6})
                f07 = floor.get(key, {}).get("sd")
                if f07 is not None:
                    ax.fill_between([i - 0.3, i + 0.3], -f07, f07, color=style.SAMPLE_FILL[k], alpha=0.5, lw=0)
            ax.axhline(0, color=style.MUTED, lw=0.8)
            ax.set_xticks(range(3), ["S1", "S2", "S3"])
            if col == 0:
                style.labels(ax, None, f"trueE {'resolution' if kind == 'res' else 'bias'}: seed - mean")
            style.tag(ax, f"{lo:g}-{hi:g} GeV", loc="upper right")
    style.save(fig, out, "metric_spread_by_seed", caption="""
Test-set trueE resolution (top) and bias (bottom) per sample at 1-3 and 3-6 GeV true energy, for each of the four seeds,
shown as the difference from the four-seed mean (percentage points). Shaded band: +-1 sd of the same metric over the four
r07 runs (constant LR, r07 weighting, unseeded; 20261120_noise-floor-1to3). Points inside the band mean the seed spread
of flipped green is no larger than r07's run-to-run spread.""")


def plot_binned(binned, out):
    fig, axes = style.figure(3, 2, size=(4.6, 3.6))
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    for col, k in enumerate(["1", "2", "3"]):
        for j, s in enumerate(sorted(binned)):
            st = style.SERIES[j]
            for row, what in enumerate(("res", "bias")):
                axes[row][col].plot(c, 100 * binned[s][k][what], color=st["color"], marker=st["marker"],
                                    ls=st["ls"], ms=4, lw=1.2, label=f"seed {s}")
        style.tag(axes[0][col], f"S{k}", loc="upper right")
        style.labels(axes[1][col], style.E_TRUE, None)
    style.labels(axes[0][0], None, "trueE resolution (%)")
    style.labels(axes[1][0], None, "trueE bias (%)")
    axes[0][0].legend(fontsize=9)
    style.save(fig, out, "binned_by_seed", caption="""
trueE resolution ((q84 - q16)/2, top) and bias (median, bottom) of the test-set relative error in 0.5 GeV bins of true
energy, per sample, for each of the four flipped-green seeds (bins with fewer than 50 events left out).""")


def plot_disagreement(dis, out):
    fig, ax = style.figure()
    for k in ["1", "2", "3"]:
        d = 100 * dis[k]
        ax.hist(d, bins=np.linspace(0, 15, 61), histtype="step", lw=1.6, density=True, color=style.SAMPLE_STYLE[k]["color"],
                label=f"{style.SAMPLE_STYLE[k]['label']}: median {np.median(d):.2f}")
    style.labels(ax, "per-event sd over seeds of trueE relative error (%)", "events (normalised)")
    ax.legend(fontsize=9)
    style.tag(ax, "FHC test set, 1-3 GeV true energy", loc="upper left")
    style.save(fig, out, "event_disagreement", caption="""
For each test event with 1-3 GeV true energy, the sample sd over the four seeds of the trueE relative error: how much
four models trained identically except for the seed disagree on the same event. Medians in the legend (percentage
points). Compare with the per-sample resolution (S1 about 7%, S2 about 11%, S3 about 17% at 1-3 GeV).""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    os.makedirs(a.out)
    floor = json.load(open(FLOOR))["fhc"]
    per_seed, tr, binned, errs, inputs, ref = {}, {}, {}, {}, {}, None
    for s, name in RUNS.items():
        run_dir = os.path.join(RUNS_ROOT, name, "fhc")
        sc = scorecard_of(run_dir)
        mdir = sc["model_dir"]
        cfg = json.load(open(os.path.join(mdir, "input.json")))
        if cfg["seed"] != s:
            sys.exit(f"{name}: config seed {cfg['seed']} != {s}")
        smp, true, pred, fp = load_test_predictions(cfg, mdir)
        if fp != sc["test_set"]["fingerprint_sha256"]:
            sys.exit(f"{name}: test-set fingerprint differs from its scorecard")
        if not all(np.isfinite(v).all() for v in pred.values()):
            sys.exit(f"{name}: non-finite predictions")
        if ref is None:
            ref = dict(fp=fp, smp=smp, tE=true["trueE"])
        elif fp != ref["fp"] or not np.array_equal(smp, ref["smp"]):
            sys.exit(f"{name}: test rows differ from seed 1")
        per_seed[s], errs[s] = run_metrics(smp, true, pred, fp)
        tr[s] = training(run_dir, cfg, json.load(open(os.path.join(mdir, "checkpoint_metadata.json"))))
        binned[s] = {}
        for k in ["1", "2", "3"]:
            m = smp == k
            b, r = metrics.binned_bias_resolution(true["trueE"][m], errs[s][m], EDGES)
            binned[s][k] = dict(bias=b, res=r)
        scp = os.path.join(run_dir, "scorecard", "scorecard.json")
        inputs[name] = dict(scorecard=scp, scorecard_sha256=sha256_file(scp), model_dir=mdir, seed=s)
        last_cfg = cfg

    # event level: disagreement between seeds on the same test events
    E = np.stack([errs[s] for s in sorted(errs)])
    win = (ref["tE"] >= 1.0) & (ref["tE"] < 3.0)
    dis, ev = {}, {}
    for k in ["1", "2", "3"]:
        m = win & (ref["smp"] == k)
        dis[k] = np.std(E[:, m], axis=0, ddof=1)
        c = np.corrcoef(E[:, m])
        ev[k] = dict(n=int(m.sum()), median_event_sd_pct=float(100 * np.median(dis[k])),
                     mean_pairwise_corr=float(c[np.triu_indices(len(E), 1)].mean()))

    # tables
    keys = [k for k in per_seed[1]]
    rows, facts = [], {}
    for key in keys:
        v = np.array([per_seed[s][key] for s in sorted(per_seed)])
        sd = float(np.std(v, ddof=1))
        f07 = floor.get(key, {}).get("sd")
        facts[key] = dict(values=v.tolist(), mean=float(v.mean()), sd=sd, r07_sd=f07,
                          ratio_to_r07=None if not f07 else sd / f07)
        rows.append([key] + [f"{x:.2f}" for x in v] + [f"{v.mean():.2f}", f"{sd:.3f}",
                    "-" if f07 is None else f"{f07:.3f}", "-" if not f07 else f"{sd / f07:.2f}"])
    trows = [[f"seed {s}", f["epochs_run"], f["stop_epoch"], f["best_epoch"], f"{f['best_valid_loss']:.5f}",
              f"{f['lr_at_best']:.2e}", f"{f['lr_at_stop']:.2e}", f"{f['late_jitter_pct']:.2f}"] for s, f in sorted(tr.items())]
    col = lambda name: np.array([tr[s][name] for s in sorted(tr)], float)
    tsum = {n: dict(mean=float(col(n).mean()), sd=float(np.std(col(n), ddof=1)), min=float(col(n).min()),
                    max=float(col(n).max())) for n in ("stop_epoch", "best_epoch", "best_valid_loss", "late_jitter_pct")}

    plot_curves(tr, last_cfg, a.out)
    plot_metrics(per_seed, floor, a.out)
    plot_binned(binned, a.out)
    plot_disagreement(dis, a.out)

    md = ["# Run-to-run spread of r10_cos-flipgreen (early stopping on), seeds 1-4, FHC test set", "",
          f"Test-set fingerprint `{ref['fp'][:12]}`. Metrics in percentage points (peak pull: points of relative error). "
          "sd = sample sd over the 4 seeds; r07 sd = the same over r07-r07d (constant LR, r07 weighting, unseeded); "
          "ratio < 1 means less spread than r07.", "", "## Training and early stopping", "",
          report.table(["run", "epochs run", "stop epoch", "best epoch", "best valid loss", "LR at best", "LR at stop",
                        "late jitter (%)"], trows), "",
          "Over seeds: " + "; ".join(f"{n} mean {v['mean']:.4g}, sd {v['sd']:.3g}, range {v['min']:.4g}-{v['max']:.4g}"
                                    for n, v in tsum.items()), "", "## Event-level disagreement at 1-3 GeV", "",
          report.table(["sample", "events", "median per-event sd of trueE rel. error (%)", "mean pairwise correlation"],
                       [[f"S{k}", v["n"], f"{v['median_event_sd_pct']:.2f}", f"{v['mean_pairwise_corr']:.3f}"]
                        for k, v in ev.items()]), "", "## Test metrics per seed", "",
          report.table(["metric", "seed 1", "seed 2", "seed 3", "seed 4", "mean", "sd", "r07 sd", "ratio"], rows), ""]
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, "summary.json"), dict(
        test_fingerprint=ref["fp"], metrics=facts, training={s: {k: v for k, v in f.items() if k not in ("train", "valid")}
                                                             for s, f in tr.items()},
        training_summary=tsum, event_disagreement=ev), sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__)), command=" ".join([sys.executable] + sys.argv),
        inputs=dict(runs=inputs, noise_floor=FLOOR, noise_floor_sha256=sha256_file(FLOOR))))
    print("\n".join(md))


if __name__ == "__main__":
    main()
