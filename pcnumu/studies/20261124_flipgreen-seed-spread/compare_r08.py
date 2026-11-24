"""Flipped-green cosine LR against constant LR (r08), seeds 1-4 each: mean and run-to-run spread side by side.

    python -I pcnumu/studies/20261124_flipgreen-seed-spread/compare_r08.py --pair early --out OUT
    python -I pcnumu/studies/20261124_flipgreen-seed-spread/compare_r08.py --pair 50ep  --out OUT

Plan r08-comparisons-20261119 section 2, stage 2 (Oscar, 24 Nov). Two sets of four runs that differ only in seed:
  early: r10_cos-flipgreen(-seedN) against r08_per-sample-flat(-seedN), both with r08's early stopping;
  50ep:  r10_cos-flipgreen-50ep(-seedN) against r11_r08-50ep(-seedN), early stopping off, each run's own best_model.zip
         (the raw pick; the smoothed pick needs pcnumu/eval/pick_epoch.py and is not used here).
Per run the model folder named by its saved scorecard and core.data.load_test_predictions (fingerprint checked; all eight
on one test set). Metrics as seed_spread.py (per sample, 0.5-6 / 1-3 / 3-6 GeV, trueE and trueLepE bias and resolution,
ellipse, peak pull). Per metric: each set's mean and sd; the difference of means (flipped green - r08) with a Welch t-test
p-value; the sd ratio with a two-sided F-test p-value. With 4 runs per set only large effects are detectable; p-values
are not corrected for the number of metrics. Also: stopping epochs and validation-loss curves for both sets, and the
event-level disagreement between seeds within each set at 1-3 GeV.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as sst

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
import seed_spread as S  # noqa: E402  (same study: metric definitions)
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import (code_hashes, code_version, load_test_predictions, parse_losses,  # noqa: E402
                              scorecard_of, sha256_file)
from transformer_ee.train.scheduler import lr_factor  # noqa: E402

R = "/data/nova/chow/pcnumu-runs"
PAIRS = {
    "early": {"flipped green": [f"{R}/r10/r10_cos-flipgreen"] + [f"{R}/r10/r10_cos-flipgreen-seed{s}" for s in (2, 3, 4)],
              "r08 (constant LR)": [f"{R}/r08_per-sample-flat"] + [f"{R}/r08/r08_per-sample-flat-seed{s}" for s in (2, 3, 4)]},
    "50ep": {"flipped green": [f"{R}/r10/r10_cos-flipgreen-50ep"] + [f"{R}/r10/r10_cos-flipgreen-50ep-seed{s}" for s in (2, 3, 4)],
             "r08 (constant LR)": [f"{R}/r11/r11_r08-50ep"] + [f"{R}/r11/r11_r08-50ep-seed{s}" for s in (2, 3, 4)]},
}


def load_set(dirs):
    out = []
    for d in dirs:
        run_dir = os.path.join(d, "fhc")
        sc = scorecard_of(run_dir)
        mdir = sc["model_dir"]
        cfg = json.load(open(os.path.join(mdir, "input.json")))
        meta = json.load(open(os.path.join(mdir, "checkpoint_metadata.json")))
        smp, true, pred, fp = load_test_predictions(cfg, mdir)
        if fp != sc["test_set"]["fingerprint_sha256"] or not all(np.isfinite(v).all() for v in pred.values()):
            sys.exit(f"{d}: fingerprint differs from its scorecard, or non-finite predictions")
        m, err = S.run_metrics(smp, true, pred, fp)
        losses, _ = parse_losses(os.path.join(run_dir, "train.log"))
        sch = cfg.get("lr_scheduler")
        es = meta["early_stopping"]
        stop = es["triggered_epoch"] if es.get("triggered") else None
        lr = lambda e: cfg["optimizer"]["kwargs"]["lr"] * (lr_factor(sch, e + 1) if sch else 1.0)
        out.append(dict(name=os.path.basename(d), seed=cfg["seed"], fp=fp, smp=smp, tE=true["trueE"], metrics=m, err=err,
                        valid=[x[2] for x in losses], best=meta["best_model"]["epoch"],
                        best_loss=meta["best_model"]["validation_loss"], stop=stop, epochs=len(losses),
                        lr_best=lr(meta["best_model"]["epoch"]),
                        scorecard=os.path.join(run_dir, "scorecard", "scorecard.json")))
    if sorted(r["seed"] for r in out) != [1, 2, 3, 4]:
        sys.exit(f"seeds are {[r['seed'] for r in out]}, expected 1-4")
    return out


def disagreement(runs):
    E = np.stack([r["err"] for r in runs])
    win = (runs[0]["tE"] >= 1.0) & (runs[0]["tE"] < 3.0)
    return {k: float(100 * np.median(np.std(E[:, win & (runs[0]["smp"] == k)], axis=0, ddof=1))) for k in "123"}


def plot_curves(sets, pair, out):
    style.use()
    fig, axes = style.figure(2, 1, size=(6.0, 4.4), sharey=True)
    for ax, (label, runs) in zip(axes, sets.items()):
        for j, r in enumerate(sorted(runs, key=lambda x: x["seed"])):
            st = style.SERIES[j]
            ax.plot(range(len(r["valid"])), r["valid"], color=st["color"], ls=st["ls"], lw=1.4,
                    label=f"seed {r['seed']}: best {r['best']}" + (f", stop {r['stop']}" if r["stop"] is not None else ""))
            ax.plot(r["best"], r["valid"][r["best"]], "o", color=st["color"], ms=6)
            if r["stop"] is not None:
                ax.plot(r["stop"], r["valid"][r["stop"]], "x", color=st["color"], ms=8, mew=2)
        ax.set_ylim(0.0765, 0.0880)
        style.labels(ax, "Epoch (zero-based)", "Validation loss (r08 weights)" if ax is axes[0] else None)
        style.tag(ax, label, loc="upper left")
        ax.legend(loc="upper right", fontsize=9)
    style.save(fig, out, f"valid_loss_{pair}", caption=f"""
Validation loss (r08 per-sample weights) per epoch for the four seeds of each set ({pair}): flipped-green cosine LR
(left) and constant LR 1e-4 (r08, right); otherwise identical training. Circles: best (saved) epoch; crosses: where r08's
early-stopping rule fired (early-stopped set only). y axis cut at 0.088.""")


def plot_metric_sets(sets, keys, out, pair):
    fig, axes = style.figure(len(keys), 1, size=(2.6, 3.8))
    for ax, key in zip(axes, keys):
        for i, (label, runs) in enumerate(sets.items()):
            v = np.array([r["metrics"][key] for r in runs])
            ax.plot(i + np.linspace(-0.12, 0.12, v.size), v, **{**style.SERIES[i], "ls": "none", "ms": 6})
            ax.errorbar(i + 0.25, v.mean(), yerr=v.std(ddof=1), color=style.SERIES[i]["color"], capsize=3, marker="_", ms=12)
        ax.set_xticks([0, 1], ["cosine", "r08"])
        ax.set_xlim(-0.5, 1.6)
        style.tag(ax, key.replace(" trueE", "\ntrueE").replace(" trueLepE", "\ntrueLepE"), loc="upper left")
    style.labels(axes[0], None, "value (%) ; points = seeds, bar = mean +- sd")
    style.save(fig, out, f"metrics_{pair}", caption=f"""
Selected test-set metrics ({pair}) for the four seeds of each set (points) with the set mean +- sd (bar):
flipped-green cosine LR against constant LR (r08). Percentage points; peak pull in points of relative error.""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", choices=PAIRS, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    sets = {label: load_set(dirs) for label, dirs in PAIRS[a.pair].items()}
    fps = {r["fp"] for runs in sets.values() for r in runs}
    if len(fps) != 1:
        sys.exit("the eight runs were not scored on one test set")
    os.makedirs(a.out)
    (la, A), (lb, B) = sets.items()
    rows, facts = [], {}
    for key in A[0]["metrics"]:
        va, vb = (np.array([r["metrics"][key] for r in runs]) for runs in (A, B))
        sa, sb = va.std(ddof=1), vb.std(ddof=1)
        p_mean = float(sst.ttest_ind(va, vb, equal_var=False).pvalue)
        f = (sa / sb) ** 2 if sb > 0 else np.inf
        p_sd = float(min(1.0, 2 * min(sst.f.cdf(f, 3, 3), sst.f.sf(f, 3, 3))))
        facts[key] = dict(cosine=va.tolist(), r08=vb.tolist(), diff=float(va.mean() - vb.mean()), p_mean=p_mean,
                          sd_cosine=float(sa), sd_r08=float(sb), sd_ratio=float(sa / sb) if sb else None, p_sd=p_sd)
        rows.append([key, f"{va.mean():.2f} ± {sa:.3f}", f"{vb.mean():.2f} ± {sb:.3f}", f"{va.mean() - vb.mean():+.2f}",
                     f"{p_mean:.3f}", f"{sa / sb:.2f}" if sb else "-", f"{p_sd:.3f}"])
    srows = []
    for label, runs in sets.items():
        g = lambda k: np.array([r[k] for r in runs], float)
        stop = [r["stop"] for r in runs]
        srows.append([label, ", ".join(str(r["best"]) for r in runs), f"{g('best').std(ddof=1):.2f}",
                      ", ".join("-" if s is None else str(s) for s in stop),
                      "-" if None in stop else f"{np.std(stop, ddof=1):.2f}",
                      f"{g('best_loss').mean():.5f} ± {g('best_loss').std(ddof=1):.5f}",
                      " / ".join(f"{v:.2f}" for v in disagreement(runs).values())])
    plot_curves(sets, a.pair, a.out)
    plot_metric_sets(sets, ["S1 1-3 trueE res", "S2 1-3 trueE res", "S3 1-3 trueE res", "S1 1-3 trueE bias",
                            "S3 peak pull"], a.out, a.pair)
    md = [f"# Flipped-green cosine LR vs constant LR (r08), seeds 1-4 each: {a.pair}", "",
          f"FHC test set `{fps.pop()[:12]}`. Values: mean ± sd over 4 seeds (percentage points; peak pull in points of "
          "relative error). diff = cosine - r08; p(mean) Welch t-test; sd ratio = sd(cosine)/sd(r08), p(sd) two-sided "
          "F-test (3, 3 dof). 4 runs per set: only large effects show; p-values not corrected for many metrics.", "",
          "## Training and stopping", "",
          report.table(["set", "best epochs (seeds 1-4)", "sd", "stop epochs", "sd", "best valid loss",
                        "event disagreement S1/S2/S3 at 1-3 GeV (median sd, %)"], srows), "",
          "## Test metrics", "",
          report.table(["metric", la, lb, "diff", "p(mean)", "sd ratio", "p(sd)"], rows), ""]
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, "summary.json"), dict(pair=a.pair, metrics=facts, training={
        label: [{k: r[k] for k in ("name", "seed", "best", "stop", "epochs", "best_loss", "lr_best")} for r in runs]
        for label, runs in sets.items()}), sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__), os.path.join(HERE, "seed_spread.py")),
        command=" ".join([sys.executable] + sys.argv),
        inputs={r["name"]: dict(scorecard=r["scorecard"], scorecard_sha256=sha256_file(r["scorecard"]))
                for runs in sets.values() for r in runs}))
    print("\n".join(md))


if __name__ == "__main__":
    main()
