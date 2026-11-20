"""Run-to-run noise floor at 1-3 and 3-6 GeV from the four identical r07 trainings (r07, r07b, r07c, r07d).

    python -I pcnumu/studies/20261120_noise-floor-1to3/noise_floor.py --out /data/nova/chow/pcnumu-analysis/studies/20261120_noise-floor-1to3

The 10 Nov noise floor (vault findings/2026-11-10-r07-noise-floor.md) covers the 0.5-6 GeV headline window. The r08
comparisons (plan r08-comparisons-20261119, section 5 item 9) judge 1-3 GeV metrics, so this recomputes the spread there.
For each horn and run: the model folder named by the run's saved scorecard, test predictions through
core.data.load_test_predictions (row-aligned, fingerprint checked against the scorecard), and per sample (1, 2, 3, all)
in true-trueE windows [1, 3) and [3, 6) GeV: trueE and trueLepE bias and resolution (core.metrics.stats), the ellipse
fraction with the frozen axes (core.metrics.ellipse_axes / inside_ellipse), plus each sample's peak pull
(core.metrics.peak_measures). Spread = sample sd over the 4 runs (n - 1). Thresholds for a difference between two
single runs: 2.8 sd (2 sqrt(2) sd, optimistic) and 4.5 sd (Student t, 3 dof; 13 Nov qualification).
r07-r07d are unseeded, r07's weighting (not r08's), and early-stopped at different epochs: a rough guide only.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import metrics, report  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, load_test_predictions, scorecard_of, sha256_file  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
RUNS = ["r07_s1-subsample", "r07b_s1-subsample-repeat", "r07c_s1-subsample-repeat", "r07d_s1-subsample-repeat"]
WINDOWS = [(1.0, 3.0), (3.0, 6.0)]
SAMPLES = ["1", "2", "3", "all"]


def run_metrics(run_dir):
    sc = scorecard_of(run_dir)
    mdir = sc["model_dir"]
    cfg = json.load(open(os.path.join(mdir, "input.json")))
    smp, true, pred, fp = load_test_predictions(cfg, mdir)
    if fp != sc["test_set"]["fingerprint_sha256"]:
        sys.exit(f"{run_dir}: test-set fingerprint differs from its scorecard")
    ax = metrics.ellipse_axes(fp)
    tE, tL = true["trueE"], true["trueLepE"]
    rE, rL = metrics.relative_error(pred["trueE"], tE), metrics.relative_error(pred["trueLepE"], tL)
    out = {}
    for k in SAMPLES:
        m = metrics.sample_mask(smp, k)
        for lo, hi in WINDOWS:
            w = m & (tE >= lo) & (tE < hi)
            sE, sL = metrics.stats(rE[w]), metrics.stats(rL[w])
            tag = f"{lo:g}-{hi:g}"
            out[f"S{k} {tag} trueE res"] = 100 * sE["res"]
            out[f"S{k} {tag} trueE bias"] = 100 * sE["bias"]
            out[f"S{k} {tag} trueLepE res"] = 100 * sL["res"]
            out[f"S{k} {tag} trueLepE bias"] = 100 * sL["bias"]
            inside = metrics.inside_ellipse(100 * rE[w], 100 * rL[w], ax["a_percent"], ax["b_percent"])
            out[f"S{k} {tag} ellipse"] = 100 * float(np.mean(inside)) if w.any() else float("nan")
            out[f"S{k} {tag} n"] = int(w.sum())
        if k != "all":
            out[f"S{k} peak pull"] = metrics.peak_measures(tE[m], pred["trueE"][m])["peak_pull"]
    return out, dict(scorecard=os.path.join(run_dir, "scorecard", "scorecard.json"),
                     scorecard_sha256=sha256_file(os.path.join(run_dir, "scorecard", "scorecard.json")),
                     model_dir=mdir, fingerprint=fp, ellipse_axes=ax)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    os.makedirs(a.out)
    facts, inputs = {}, {}
    md = ["# Run-to-run noise floor at 1-3 and 3-6 GeV (r07, r07b, r07c, r07d; test set)", "",
          "Percentage points (peak pull: points of relative error). sd = sample sd over 4 runs. A difference between "
          "two single runs needs about 2.8 sd (optimistic) to 4.5 sd (t, 3 dof). Rough guide: r07 weighting, "
          "unseeded, early-stopped at different epochs.", ""]
    for horn in ("fhc", "rhc"):
        per_run = {}
        for run in RUNS:
            per_run[run], inputs[f"{run}/{horn}"] = run_metrics(os.path.join(RUNS_ROOT, run, horn))
        fps = {inputs[f"{r}/{horn}"]["fingerprint"] for r in RUNS}
        if len(fps) != 1:
            sys.exit(f"{horn}: the four runs were scored on different test sets")
        keys = [k for k in per_run[RUNS[0]] if not k.endswith(" n")]
        rows, f = [], {}
        for k in keys:
            v = np.array([per_run[r][k] for r in RUNS], float)
            mean, sd = float(np.mean(v)), float(np.std(v, ddof=1))
            f[k] = dict(values=v.tolist(), mean=mean, sd=sd, sd_2p8=2.8 * sd, sd_4p5=4.5 * sd)
            rows.append([k, f"{mean:.2f}", f"{sd:.3f}", f"{2.8 * sd:.2f}", f"{4.5 * sd:.2f}"])
        f["n_events"] = {k: per_run[RUNS[0]][k] for k in per_run[RUNS[0]] if k.endswith(" n")}
        facts[horn] = f
        md += [f"## {horn.upper()} (test-set fingerprint {fps.pop()[:12]})", "",
               report.table(["metric", "mean", "sd", "2.8 sd", "4.5 sd"], rows), ""]
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, "summary.json"), facts, sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__)), command=" ".join([sys.executable] + sys.argv),
        inputs=inputs))
    print("\n".join(md))


if __name__ == "__main__":
    main()
