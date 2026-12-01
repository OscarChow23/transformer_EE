#!/usr/bin/env python
"""Compare finished TransformerEE models.

    python -I pcnumu/eval/compare.py runs --out-dir DIR --run "r04|.../result.csv" --run "r05 S3|r05.json|3"
    python -I pcnumu/eval/compare.py regional --horn fhc --sample 3 --out-dir ANALYSIS/regional-comparison-vN [--cuts v2]
    python -I pcnumu/eval/compare.py render ANALYSIS/regional-comparison-vN/fhc/s3 [.../rhc/s3]

runs      like-for-like metrics of any runs, each on its own test events (not paired). Each --run is
          LABEL|RESULT_CSV (all rows of an older run) or LABEL|CONFIG|SAMPLE (a split_column run's test rows
          of one sample). Writes summary.csv/.md, relerr_<t>.png, vs_true_<t>.png and, when all runs share
          the same events, spectrum_<t>.png.
regional  a model set (--models; default r05/r06/r08/r09) on the same held-out events of one horn and sample: regional bias/resolution,
          ellipse fraction, migration into reco [1, 4) GeV, paired-bootstrap 68% intervals and pilot checks
          (definitions: pcnumu/core/regional.py). Model folders come from each trial's saved scorecard.
          --sample 23 pools samples 2 and 3. Writes OUT/<horn>/s<sample>/{summary.json, summary.csv, counts.csv, checks.json}; refuses to
          overwrite. Nothing is written if a check fails.
          --cuts v2 (plan: pcnumu-analysis/plans/regional-comparison-v2-20261117/) adds fine reco bins
          1-4 GeV, oscillation at Asimov Z (pcnumu/core/oscillation.py; FHC nu_mu, RHC anti-nu_mu), window
          totals for reco [1, 3) (headline) and [1, 4) (legacy), raw counts for sparse bins, an exact
          check against the v1 summary in --v1-dir, and an oscillation-point sensitivity table.
render    plots and comparison.md from regional summary.json files only (no metric is computed; the v2
          P(nu_mu -> nu_mu) curve is drawn from the recorded parameters). Pass the FHC and RHC folders of
          one sample together for shared y scales. Derived files are regenerated.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pcnumu.core import data, oscillation as osc, plots, regional as rg, report, style  # noqa: E402
from pcnumu.core.metrics import (WINDOW, ellipse_axes, ellipse_fraction, in_headline_window,  # noqa: E402
                                 inside_ellipse, relative_error, stats)
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
V1_DIR = "/data/nova/chow/pcnumu-analysis/studies/20261116_regional-comparison-v1"
# Model sets for `regional`/`matrix`: (label, trial folder under the runs root, scorecard folder under <trial>/<horn>/).
# Fixed-length runs use the checkpoint picked by the agreed rule (pcnumu/eval/pick_epoch.py, smoothed matched
# validation; plan r08-comparisons-20261119 section 3), whose scorecard lives in picks/scorecard_smoothed.
PICKED = "picks/scorecard_smoothed"
MODEL_SETS = {
    "r05-r09": dict(reference="r05", models=[
        ("r05", "r05_v3data-allsamples_v3features", "scorecard"), ("r06", "r06_flat-alpha001", "scorecard"),
        ("r08", "r08_per-sample-flat", "scorecard"), ("r09", "r09_per-sample-flat-r05shares", "scorecard")]),
    "r10-r11": dict(reference="r08", models=[  # 23 Nov: every r10/r11 run is one change from r08
        ("r08", "r08_per-sample-flat", "scorecard"), ("r08-50ep", "r11/r11_r08-50ep", PICKED),
        ("cosFG", "r10/r10_cos-flipgreen", "scorecard"), ("cosFG-50ep", "r10/r10_cos-flipgreen-50ep", PICKED),
        ("A", "r11/r11_sampler-A", PICKED), ("A-flat8", "r11/r11_sampler-A-flat8", PICKED),
        ("B2n", "r11/r11_sampler-B2n", PICKED), ("Ccap10", "r11/r11_sampler-Ccap10", PICKED)]),
    # 26 Nov: r12 groups. Shared models first in the same order so they keep their colour in both sets.
    "r12-lr": dict(reference="B2n", models=[  # r12 B2n + linear-cosine LR, each one change from B2n
        ("r08", "r08_per-sample-flat", "scorecard"), ("cosFG-50ep", "r10/r10_cos-flipgreen-50ep", PICKED),
        ("B2n", "r11/r11_sampler-B2n", PICKED),
        ("B2n-lin-P6.25", "r12/r12_b2n-lin-P6.25-a0.5", PICKED),
        ("B2n-lin-P12.5", "r12/r12_b2n-lin-P12.5-a0.5", PICKED)]),
    "r12-flat": dict(reference="r08-50ep", models=[  # r12 extended flattening; same 50-epoch rules as r08-50ep
        ("r08", "r08_per-sample-flat", "scorecard"), ("cosFG-50ep", "r10/r10_cos-flipgreen-50ep", PICKED),
        ("B2n", "r11/r11_sampler-B2n", PICKED), ("r08-50ep", "r11/r11_r08-50ep", PICKED),
        ("flat-ext", "r12/r12_flat-ext", PICKED),
        # early-stopped view of flat-ext (studies/20261126_flat-ext-earlystop), the like-for-like partner of r08
        ("flat-ext-ES", "r12/r12_flat-ext-earlystop", "scorecard")]),
}
DEFAULT_SET = "r05-r09"
REGIONAL_SCHEMA = "pcnumu-regional-comparison/1"
REGIONAL_SCHEMA_V2 = "pcnumu-regional-comparison/2"
TARGETS = ["trueE", "trueLepE"]
# Prototype (17 Nov, throwaway scratchpad script, 4000-point interpolation grid): FHC S3 oscillated totals of
# all sources >= 4 GeV into reco [1, 4), rounded to 0.01 percentage points. Sanity check only, +-0.01 pp.
PROTOTYPE_FHC_S3_LEGACY_OSC_PCT = {"r05": 13.73, "r06": 9.11, "r08": 17.93, "r09": 18.16}
PROTOTYPE_TOL_PP = 0.01
# D4: headline window totals at nearby oscillation points (point values only, no bootstrap).
SENSITIVITY = [("dm32_2.38e-3", dict(dm32=2.38e-3)), ("dm32_2.50e-3", dict(dm32=2.50e-3)),
               ("ss23_0.45", dict(ss23=0.45))]
CAVEAT = ("nu_mu-only MC, oscillated at NOvA 2024 best fit (Asimov Z; 3-flavour, constant-density matter); "
          "no backgrounds (NC, nu_e, nu_tau, cosmics), no event weights, not POT-normalised; "
          "bands are MC statistics only.")


# ======================= runs =======================
def load_run(spec):
    parts = spec.split("|")
    if len(parts) == 2:
        label, path = parts
        true, pred = data.load_result_csv(path, TARGETS)
        return label, path, true, pred
    label, config, sample = parts
    cfg = json.load(open(config))
    model_dir = data.find_model_dir(cfg["save_path"])
    smp, true, pred, _ = data.load_test_predictions(cfg, model_dir)
    m = smp == sample
    return (label, os.path.join(model_dir, "result.csv") + f" (sample {sample})",
            {t: true[t][m] for t in TARGETS}, {t: pred[t][m] for t in TARGETS})


def cmd_runs(a):
    if os.path.exists(a.out_dir):
        sys.exit(f"refusing to overwrite {a.out_dir}")
    runs = [load_run(s) for s in a.run]
    os.makedirs(a.out_dir)
    rows = []
    for t in TARGETS:
        for label, _, true, pred in runs:
            r = relative_error(pred[t], true[t])
            in_win = in_headline_window(true["trueE"])
            for win, wm in (("all E", np.ones(r.size, bool)), (f"trueE {WINDOW[0]}-{WINDOW[1]} GeV", in_win)):
                rows.append(dict(target=t, run=label, window=win, **stats(r[wm])))
    pl.DataFrame(rows).write_csv(os.path.join(a.out_dir, "summary.csv"))
    with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
        f.write("# Run comparison\n\n" + "".join(f"- {label}: `{src}`\n" for label, src, _, _ in runs) +
                "\nr = (pred - true)/true; bias = median(r); resolution = (q84 - q16)/2. "
                "Each run on its own test events (not paired).\n\n")
        f.write(report.stats_table(rows, "run"))

    style.use()
    sty = style.SERIES
    for t in TARGETS:
        series = [(label, st, relative_error(pred[t], true[t])[in_headline_window(true["trueE"])])
                  for (label, _, true, pred), st in zip(runs, sty)]
        fig = plots.relerr_hist(series, f"{t}: (pred − true) / true", tag=f"trueE {WINDOW[0]:g}–{WINDOW[1]:g} GeV")
        style.save(fig, a.out_dir, f"relerr_{t}", formats=("png",))
        hi = 6.0 if t == "trueE" else 5.0
        fig, _ = plots.bias_resolution_panels(
            [(label, st, true[t], relative_error(pred[t], true[t])) for (label, _, true, pred), st in zip(runs, sty)],
            np.arange(WINDOW[0], hi + 1e-9, 0.25), f"True {t} (GeV)",
            tag=f"{t}, true {t} ≥ {WINDOW[0]:g} GeV")
        style.save(fig, a.out_dir, f"vs_true_{t}", formats=("png",))
        # Shapes, not just errors: does the predicted spectrum reproduce the true one?
        if all(np.array_equal(runs[0][2][t], tr[t]) for _, _, tr, _ in runs):
            bins = np.arange(0.0, hi + 1e-9, 0.1)
            fig, (ax1, ax2) = style.figure(nrows=2, size=(6.4, 3.0), sharex=True,
                                           gridspec_kw=dict(height_ratios=(3, 1), hspace=0))
            n_true = np.histogram(runs[0][2][t], bins)[0]
            ax1.stairs(n_true, bins, fill=True, color="#d0d0d0", label="True")
            for (label, _, _, pred), st in zip(runs, sty):
                n = np.histogram(pred[t], bins)[0]
                ax1.stairs(n, bins, color=st["color"], ls=st["ls"], lw=1.6, label=f"Reco {label}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    ax2.stairs(n / n_true, bins, color=st["color"], ls=st["ls"], lw=1.6)
            ax2.axhline(1, color=style.MUTED, lw=1, ls=":")
            ax2.set_ylim(0.5, 1.5)
            style.labels(ax1, None, "Test events / 0.1 GeV")
            style.labels(ax2, f"{t} (GeV)", "Reco / true")
            ax1.legend(loc="upper right", fontsize=10)
            style.save(fig, a.out_dir, f"spectrum_{t}", formats=("png",))
    print(f"wrote {a.out_dir}")
    print(open(os.path.join(a.out_dir, "summary.md")).read())


# ======================= regional =======================
def resolve_models(horn, runs_root, model_set=DEFAULT_SET):
    out = []
    for label, trial, sc_dir in MODEL_SETS[model_set]["models"]:
        sc_path = os.path.join(runs_root, trial, horn, sc_dir, "scorecard.json")
        if not os.path.exists(sc_path):
            sys.exit(f"{label}: no scorecard at {sc_path}")
        sc = json.load(open(sc_path))
        out.append(dict(label=label, trial=trial, scorecard_path=sc_path, scorecard_sha256=data.sha256_file(sc_path),
                        scorecard=sc, model_dir=sc["model_dir"]))
    return out


def load_all(models, sample):
    """Load and cross-check every model's aligned test predictions; exit on any failure."""
    fail, data_paths = [], set()
    for mod in models:
        cfg = json.load(open(os.path.join(mod["model_dir"], "input.json")))
        mod["cfg"] = cfg
        data_paths.add(cfg["data_path"])
        if cfg["data_path"] != mod["scorecard"]["data_path"]:
            fail.append(f"{mod['label']}: input.json data_path differs from scorecard data_path")
        if cfg["target"][:2] != TARGETS:
            fail.append(f"{mod['label']}: targets {cfg['target']} are not [trueE, trueLepE, ...]")
        saved = mod["scorecard"]["provenance"]["hashes"]
        mod["hashes"] = {}
        for name in ("result.csv", "input.json"):
            h = data.sha256_file(os.path.join(mod["model_dir"], name))
            if h != saved[name]:
                fail.append(f"{mod['label']}: {name} sha256 differs from the hash its scorecard recorded")
            mod["hashes"][name] = h
    if len(data_paths) != 1:
        fail.append(f"models use different data_path values: {sorted(data_paths)}")
    if fail:
        sys.exit("input checks failed:\n  " + "\n  ".join(fail))

    ref = None
    for mod in models:
        smp, true, pred, fp = data.load_test_predictions(mod["cfg"], mod["model_dir"])  # exits on mismatch
        print(f"  {mod['label']}: aligned {smp.size} test rows, fingerprint {fp[:12]}")
        if fp != mod["scorecard"]["test_set"]["fingerprint_sha256"]:
            fail.append(f"{mod['label']}: recomputed fingerprint differs from its scorecard")
        if smp.size != mod["scorecard"]["test_set"]["n"]:
            fail.append(f"{mod['label']}: test row count differs from its scorecard")
        for t in TARGETS:
            if not np.all(np.isfinite(pred[t])):
                fail.append(f"{mod['label']}: {int(np.sum(~np.isfinite(pred[t])))} nonfinite pred_{t}")
        if ref is None:
            ref = dict(smp=smp, true=true, fp=fp)
        else:
            if fp != ref["fp"] or not np.array_equal(smp, ref["smp"]):
                fail.append(f"{mod['label']}: test rows differ from {models[0]['label']}")
            for t in TARGETS:
                if not np.array_equal(true[t], ref["true"][t]):
                    fail.append(f"{mod['label']}: source truths for {t} differ from {models[0]['label']}")
        mod["pred_all"] = pred
    n_rows, n_unique, id_smp = data.scan_test_ids(data_paths.pop(), models[0]["cfg"]["split_column"])
    if n_unique != n_rows:
        fail.append(f"{n_rows - n_unique} duplicate test event IDs ({'/'.join(data.ID_COLUMNS)})")
    if not np.array_equal(id_smp, ref["smp"]):
        fail.append("sample labels from the ID scan differ from the loader's")
    for k in sample:
        if k not in set(ref["smp"]):
            fail.append(f"sample {k} has no test rows")
    if fail:
        sys.exit("alignment checks failed:\n  " + "\n  ".join(fail))
    return ref, dict(n_rows=n_rows, n_unique_ids=n_unique)


def legacy_check(mod, smp_all, true_all, axes, sample):
    """Pilot check 1: this code path reproduces the saved whole-window scorecard values exactly."""
    sel = (smp_all == sample) & in_headline_window(true_all["trueE"])
    r = {k: relative_error(mod["pred_all"][k], true_all[k]) for k in TARGETS}
    s = stats(r["trueE"][sel])
    x, y = 100 * r["trueE"][sel], 100 * r["trueLepE"][sel]
    a, b = axes["a_percent"], axes["b_percent"]
    frac = float(np.mean(inside_ellipse(x, y, a, b)))
    via_fn = ellipse_fraction(x, y, a, b)["unbinned_fraction"]
    saved_m = mod["scorecard"]["metrics"]["trueE"][sample]
    saved_e = mod["scorecard"]["ellipse"]["by_sample"][sample]["fraction"]
    rows = [("bias", float(s["bias"]), saved_m["bias"]), ("resolution", float(s["res"]), saved_m["resolution"]),
            ("ellipse_fraction", frac, saved_e), ("ellipse_fraction_via_scorecard_fn", via_fn, saved_e)]
    detail = {k: dict(recomputed=v, saved=sv, abs_diff=abs(v - sv)) for k, v, sv in rows}
    detail["n"] = dict(recomputed=s["n"], saved=saved_m["n"])
    ok = all(d["abs_diff"] <= rg.LEGACY_ATOL for k, d in detail.items() if k != "n") and s["n"] == saved_m["n"]
    return dict(name=f"1 legacy reproduction {mod['label']} S{sample}", passed=bool(ok), detail=detail)


def v2_checks(a, point, events, weights, t, ref_fp, cuts):
    """Checks that only a v2 run makes: exact v1 reproduction, prototype sanity (FHC S3), oscillation
    weights in [0, 1], and empty-bin warnings (never a failure)."""
    out = []
    v1_path = os.path.join(a.v1_dir, a.horn, f"s{a.sample}", "summary.json")
    if not os.path.exists(v1_path):
        out.append(dict(name="6 v1 reproduction (exact)", passed=False, detail=f"missing {v1_path}"))
    else:
        v1 = json.load(open(v1_path))
        # models outside the v1 set (a different --models set) can't be reproduced; at least one must overlap
        shared = {m: v for m, v in point.items() if m in v1["results"]}
        problems, n = rg.v1_reproduction(shared, v1["results"], cuts)
        if not shared:
            problems.append("no model of this set is in the v1 summary")
        if v1["provenance"]["test_fingerprint_sha256"] != ref_fp:
            problems.append("v1 summary has a different test-set fingerprint")
        out.append(dict(name="6 v1 reproduction (exact)", passed=not problems,
                        detail=dict(v1_summary=v1_path, v1_summary_sha256=data.sha256_file(v1_path),
                                    models_compared=sorted(shared), models_not_in_v1=sorted(set(point) - set(shared)),
                                    values_compared=n, problems=problems or "none")))
    w = weights["osc"]
    out.append(dict(name="7 oscillation weights finite and in [0, 1]",
                    passed=bool(np.all(np.isfinite(w)) and w.min() >= 0 and w.max() <= 1 + 1e-9),
                    detail=dict(min=float(w.min()), max=float(w.max()), mean=float(w.mean()))))
    if a.horn == "fhc" and a.sample == "3":
        lk = rg.wkey(cuts["legacy_destination"])
        all_k = rg.wkey(cuts["migration_all"])
        got = {m: 100 * point[m][rg.vkey("window", "osc", all_k, lk)] for m in point}
        diff = {m: abs(got[m] - PROTOTYPE_FHC_S3_LEGACY_OSC_PCT[m]) for m in got if m in PROTOTYPE_FHC_S3_LEGACY_OSC_PCT}
        out.append(dict(name="8 prototype sanity, FHC S3 legacy oscillated totals (+-0.01 pp)",
                        passed=all(d <= PROTOTYPE_TOL_PP for d in diff.values()),
                        detail=dict(got_pct=got, prototype_pct=PROTOTYPE_FHC_S3_LEGACY_OSC_PCT, abs_diff_pp=diff)))
    warn = rg.empty_bin_warnings(point, cuts)
    out.append(dict(name="9 empty reco bins (warning only)", passed=True, detail=warn or "none"))
    return out


def sensitivity_table(t, events, cuts, anti):
    """D4: {point name: {model: headline-window total of all sources}} at nearby oscillation points
    (point values only)."""
    key = lambda name: rg.vkey("window", name, rg.wkey(cuts["migration_all"]), rg.wkey(cuts["headline_destination"]))  # noqa: E731
    out = {}
    for name, change in SENSITIVITY:
        w = osc.p_mumu(t, osc.with_params(osc.ASIMOV_Z, **change), antineutrino=anti, matter=True)
        out[name] = {label: rg.jnum(rg.binned_migration(t, e["p"], w, cuts, name)[key(name)])
                     for label, e in events.items()}
    return out


def cmd_regional(a):
    if a.truth_status == "verified" and not a.truth_evidence.strip():
        sys.exit("--truth-status verified needs --truth-evidence (where the exporter's truth selection is shown)")
    cuts = rg.CUT_SETS[a.cuts]
    rg.check_cuts(cuts)
    v2 = rg.has_bins(cuts)
    out = os.path.join(a.out_dir, a.horn, f"s{a.sample}")
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}; choose a new version directory")
    models = resolve_models(a.horn, a.runs_root, a.models)
    REFERENCE = MODEL_SETS[a.models]["reference"]
    print(f"{a.horn} sample {a.sample}: loading {len(models)} models")
    ref, id_scan = load_all(models, a.sample)
    axes = ellipse_axes(ref["fp"])
    if axes["provisional"]:
        sys.exit("ellipse axes for this test set are provisional; refusing to compute ellipse fractions")
    a_pct, b_pct = axes["a_percent"], axes["b_percent"]

    checks = [dict(name="0 alignment and provenance", passed=True,
                   detail=dict(fingerprint=ref["fp"], **id_scan,
                               note="positional alignment; per-row truth match rtol=1e-5 atol=1e-6; "
                                    "result.csv/input.json hashes match each scorecard"))]
    # a combined sample ("23") is checked against each component's saved scorecard value
    checks += [legacy_check(mod, ref["smp"], ref["true"], axes, k) for mod in models for k in a.sample]
    sel = np.isin(ref["smp"], list(a.sample))
    t, tmu = ref["true"]["trueE"][sel], ref["true"]["trueLepE"][sel]
    events = {}
    for mod in models:
        p, pmu = mod["pred_all"]["trueE"][sel], mod["pred_all"]["trueLepE"][sel]
        r, rmu = relative_error(p, t), relative_error(pmu, tmu)
        events[mod["label"]] = dict(p=p, r=r, inside=inside_ellipse(100 * r, 100 * rmu, a_pct, b_pct))
    weights, anti = None, a.horn == "rhc"
    if v2:
        weights = dict(unosc=np.ones(t.size), osc=osc.p_mumu(t, osc.ASIMOV_Z, antineutrino=anti, matter=True))
    point = {label: rg.model_metrics(t, e["r"], e["inside"], e["p"], cuts, weights) for label, e in events.items()}
    checks += rg.count_checks(point, t, cuts)
    boundaries = (0.5, 1, 1.5, 2.5, 3, 4, 6)
    if v2:
        boundaries = tuple(sorted(set(boundaries) | set(cuts["reco_bins"])))
    checks.append(dict(name="2/4 boundaries and availability", passed=True,
                       detail=dict(events_exactly_at_boundaries={f"{b:g}": int(np.sum(t == b))
                                                                 for b in boundaries},
                                   n_sample=int(t.size), true_min=float(t.min()), true_max=float(t.max()),
                                   n_true_ge_4=int(np.sum(t >= 4)), n_true_ge_6=int(np.sum(t >= 6)),
                                   n_true_below_0p5=int(np.sum(t < 0.5)))))
    if v2:
        checks += v2_checks(a, point, events, weights, t, ref["fp"], cuts)
    failed = [c for c in checks if not c["passed"]]
    if failed:
        print(json.dumps(failed, indent=2, default=str))
        sys.exit(f"{len(failed)} pilot checks failed; nothing written")

    reps = rg.paired_bootstrap(t, events, a.n_boot, a.seed, cuts,
                               progress=lambda i: print(f"  bootstrap {i}/{a.n_boot}"), weights=weights)
    results, paired = rg.summarise(point, reps, REFERENCE, cuts)
    data_path = models[0]["cfg"]["data_path"]
    print("hashing dataset ...")
    weights_text = "unit event weights"
    if v2:
        weights_text = ("unit event weights; 'osc' quantities weight each event by P(nu_mu -> nu_mu) at its true "
                        "energy (anti-nu_mu for RHC); the dataset's `weight` column is not applied (decision D3)")
    summary = dict(
        schema=REGIONAL_SCHEMA_V2 if v2 else REGIONAL_SCHEMA,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        horn=a.horn, sample=a.sample, model_set=a.models, reference_model=REFERENCE, models=[m["label"] for m in models],
        cuts=cuts, units="fractions (display x100 as percent)", weights=weights_text,
        quantile_convention="numpy.quantile default (linear) via pcnumu.core.metrics.stats()",
        bootstrap=dict(n_boot=a.n_boot, seed=a.seed, rng="numpy default_rng", method="paired event bootstrap within "
                       "horn/sample: one resample of events per replicate, shared by all models; every statistic, "
                       "including N_D, recomputed per replicate", interval="central 68% of defined replicates",
                       meaning="finite-event uncertainty conditional on the trained models; not seed-to-seed variation",
                       low_count_flag=f"migration numerator < {rg.LOW_COUNT} or equal to its denominator"),
        ellipse=dict(lookup=axes["frozen_as"], a_percent=a_pct, b_percent=b_pct, provisional=False,
                     calibration_population="r05 sample 3, about 66% inside",
                     calibration_window="true trueE in [0.5, 6] GeV inclusive", regional_recalibration=False,
                     definition="unbinned: (100 r_nu / a)^2 + (100 r_mu / b)^2 <= 1, event-level denominator"),
        provenance=dict(code=data.code_version(), code_sha256=data.code_hashes(os.path.abspath(__file__)),
                        numpy=np.__version__,
                        dataset=dict(path=data_path, sha256=data.sha256_file(data_path), bytes=os.path.getsize(data_path)),
                        test_fingerprint_sha256=ref["fp"], id_scan=id_scan,
                        models=[dict(label=m["label"], trial=m["trial"], scorecard=m["scorecard_path"],
                                     scorecard_sha256=m["scorecard_sha256"], model_dir=m["model_dir"],
                                     hashes=m["hashes"], seed=m["cfg"].get("seed"), weight=m["cfg"].get("weight"),
                                     input_noise=m["cfg"].get("noise"), model_phys_name=m["cfg"].get("model_phys_name"))
                                for m in models]),
        results=results, paired_diff_vs_reference=paired, checks=checks,
    )
    if v2:
        summary.update(
            oscillation=osc.describe(osc.ASIMOV_Z, anti),
            oscillation_sensitivity=sensitivity_table(t, events, cuts, anti),
            truth_population=dict(status=a.truth_status, evidence=a.truth_evidence,
                                  assumption="every event is a true nu_mu CC (FHC) / anti-nu_mu CC (RHC) "
                                             "interaction; NC events, if present, should not be oscillated"),
            event_weight_column="not applied (decision D3; meaning to be confirmed)",
            display=dict(low_count=rg.LOW_COUNT, upper_limit="one-sided 84% Clopper-Pearson for 0 observed",
                         sparse_band="Wilson 68% on raw counts, scaled to the weighted fraction"),
            caveat=CAVEAT,
        )
    os.makedirs(out)
    with open(os.path.join(out, "summary.json"), "w") as f:
        f.write(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    with open(os.path.join(out, "checks.json"), "w") as f:
        f.write(json.dumps(checks, indent=1, default=str) + "\n")
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rg.csv_header(cuts))
        w.writerows(rg.csv_rows(results, a.horn, a.sample, cuts))
    dk = rg.wkey(cuts["reco_destination"])
    with open(os.path.join(out, "counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "source_true_window", "N_S", "m_S_into_reco_" + dk, "below_D", "above_D", "N_D",
                    "migration_rate", "contribution", "bootstrap_limited"])
        for label in results:
            pm = point[label]
            for sw in rg.source_windows(cuts):
                k = rg.wkey(sw)
                w.writerow([label, k, pm[f"N_S|{k}"], pm[f"m_S|{k}"], pm[f"below_D|{k}"], pm[f"above_D|{k}"],
                            pm[f"N_D|{dk}"], pm[f"migration_rate|{k}"], pm[f"contribution|{k}"],
                            results[label][f"migration_rate|{k}"]["bootstrap_limited"]])
        w.writerow([])
        w.writerow(["window_kind", "true_window", "n_events"])
        for wd in rg.stat_windows(cuts):
            w.writerow(["bias/resolution", rg.wkey(wd), point[REFERENCE][f"n|{rg.wkey(wd)}"]])
        for wd in cuts["ellipse_windows"]:
            w.writerow(["ellipse", rg.wkey(wd), point[REFERENCE][f"ellipse_n|{rg.wkey(wd)}"]])
    print(f"wrote {out}")


# ======================= render =======================
def tex(w, var="true"):
    e = rf"E_\nu^{{\rm {var}}}"
    return rf"${e} \geq {w[0]:g}$ GeV" if w[1] is None else rf"${w[0]:g} \leq {e} < {w[1]:g}$ GeV"


def txt(w):
    return f"≥ {w[0]:g}" if w[1] is None else f"[{w[0]:g}, {w[1]:g})"


def get(s, model, metric, w):
    return s["results"][model][f"{metric}|{rg.wkey(w)}"]


def pct(e):
    """(value, lo, hi) in percent; NaN where undefined."""
    f = lambda v: np.nan if v is None else 100.0 * v  # noqa: E731
    return f(e["value"]), f(e["lo68"]), f(e["hi68"])


def plot_specs(cuts):
    d = cuts["reco_destination"]
    return [  # (file, title, ylabel, metric, windows, legend-N metric, zero line)
        ("resolution", "Neutrino-energy resolution", "Resolution [%]", "resolution", cuts["resolution_windows"], "n", False),
        ("bias", "Neutrino-energy bias", "Bias [%]", "bias", cuts["bias_windows"], "n", True),
        ("migration_rate", f"Migration into {tex(d, 'reco')}", "Fraction of true-source events [%]",
         "migration_rate", cuts["migration_sources"], "N_S", False),
        ("ellipse", "Joint neutrino/muon accuracy", "Ellipse fraction [%]", "ellipse_fraction",
         cuts["ellipse_windows"], "ellipse_n", False),
    ]


def series(s, metric, windows, nmetric):
    out = []
    for w in windows:
        vals = np.array([pct(get(s, m, metric, w)) for m in s["models"]])  # (model, [v, lo, hi])
        n = get(s, s["reference_model"], nmetric, w)["value"]
        out.append((f"{tex(w)}  (N={n:,})", vals))
    return out


def limits(all_series, zero):
    v = np.concatenate([x[1].ravel() for ss in all_series for x in ss])
    v = v[np.isfinite(v)]
    lo, hi = (min(v.min(), 0.0), max(v.max(), 0.0)) if v.size else (0.0, 1.0)
    span = hi - lo or 1.0
    if zero:
        return lo - 0.15 * span, hi + 0.6 * span
    return 0.0, hi * 1.45 if hi > 0 else 1.0


def sample_label(sample):
    """'3' -> 'S3'; a pooled '23' -> 'S2+S3'."""
    return "+".join(f"S{k}" for k in sample)


def bar_axes(s, title, ylabel):
    """Canonical model-comparison axes: ALWAYS Model on x-axis, metric on y-axis (never horizontal barh)."""
    models = s["models"]
    fig, ax = style.figure(size=(max(8.8, 1.78 * len(models) + 0.7), 6.8))
    style.header(ax, title, f"{style.HORN[s['horn']]} · {sample_label(s['sample'])}")
    x = np.arange(len(models))
    max_len = max((len(str(m)) for m in models), default=0)
    rotate = len(models) > 10 or (len(models) > 6 and max_len > 14)
    ax.set_xticks(x, models, rotation=22 if rotate else 0, ha="right" if rotate else "center",
                  fontsize=10.5 if rotate else 12)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("Model", loc="right")
    ax.set_ylabel(ylabel, loc="top")
    return fig, ax, x


def grouped(s, out, name, title, ylabel, ss, ylim, zero, labeled=True, caption=None):
    """Vertical grouped bar plot: Model on x-axis, metric on y-axis, coloured per energy window with numeric labels."""
    fig, ax, x = bar_axes(s, title, ylabel)
    width = 0.84 / len(ss)
    for j, (label, vals) in enumerate(ss):
        xs = x + (j - (len(ss) - 1) / 2) * width
        v = vals[:, 0]
        ok = np.isfinite(v)
        bars = ax.bar(xs[ok], v[ok], width=width, color=style.BARS[j], edgecolor="black", linewidth=0.85,
                      label=label, zorder=2)
        assert [b.get_height() for b in bars] == v[ok].tolist(), f"{name}: drawn bar != summary value"
        e = ok & np.isfinite(vals[:, 1])
        ax.errorbar(xs[e], v[e], yerr=[v[e] - vals[e, 1], vals[e, 2] - v[e]], fmt="none", ecolor="black",
                    elinewidth=1, capsize=2.5, zorder=3)
        if labeled:
            for xi, vi, loi, hii in zip(xs[ok], v[ok], vals[ok, 1], vals[ok, 2]):
                sgn = 1 if vi >= 0 else -1
                txt = (f"{vi:+.2f}" if zero else f"{vi:.2f}").replace("-", "−")
                end = max(vi, hii) if (sgn > 0 and np.isfinite(hii)) else (
                    min(vi, loi) if (sgn < 0 and np.isfinite(loi)) else vi)
                ax.annotate(txt, (xi, end), xytext=(0, 4 * sgn), textcoords="offset points",
                            ha="center", va="bottom" if sgn > 0 else "top",
                            fontsize=8.5, annotation_clip=False)
        for xi in xs[~ok]:
            ax.text(xi, 0, "n/a", ha="center", va="bottom", fontsize=9)
    if zero:
        ax.axhline(0, color="black", linewidth=1, zorder=3)
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right", fontsize=11)
    fig.tight_layout()
    style.save(fig, out, name, caption=caption)


def contribution_values(s):
    c = s["cuts"]
    seg = [np.array([pct(get(s, m, "contribution", w)) for m in s["models"]]) for w in c["migration_sources"]]
    tot = np.array([pct(get(s, m, "contribution", c["migration_all"])) for m in s["models"]])
    return seg, tot


def contribution_plot(s, out, ylim):
    c = s["cuts"]
    fig, ax, x = bar_axes(s, f"Contribution to {tex(c['reco_destination'], 'reco')}",
                          "Fraction of reconstructed-window events [%]")
    seg, tot = contribution_values(s)
    bottom = np.zeros(len(x))
    for j, (w, vals) in enumerate(zip(c["migration_sources"], seg)):
        v = np.nan_to_num(vals[:, 0])
        bars = ax.bar(x, v, bottom=bottom, width=0.6, color=style.BARS[j], edgecolor="black", linewidth=0.85,
                      label=tex(w), zorder=2)
        # matplotlib stores a stacked height as (bottom + h) - bottom, so compare to float precision
        assert np.allclose([b.get_height() for b in bars], v, rtol=0, atol=1e-9), \
            "contribution: drawn segment != summary value"
        for i, (b0, h) in enumerate(zip(bottom, v)):
            if h > 0.06 * ylim[1]:
                ax.text(i, b0 + h / 2, f"{h:.1f}", ha="center", va="center", fontsize=11, color="white")
        bottom = bottom + v
    assert np.allclose(bottom, np.nan_to_num(tot[:, 0]), rtol=0, atol=1e-9), "stack total != >=4 contribution"
    e = np.isfinite(tot[:, 1])
    ax.errorbar(x[e], tot[e, 0], yerr=[tot[e, 0] - tot[e, 1], tot[e, 2] - tot[e, 0]], fmt="none", ecolor="black",
                elinewidth=1, capsize=3, zorder=3, label=f"Total {tex(c['migration_all'])}, 68% interval")
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right", fontsize=11)
    style.save(fig, out, "migration_contribution")


def cell(e, digits=2):
    v, lo, hi = pct(e)
    if not np.isfinite(v):
        return "undefined"
    if not np.isfinite(lo):
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def render_md(s, summary_sha):
    c, ms, ref = s["cuts"], s["models"], s["reference_model"]
    n = lambda w, k="n": f"{get(s, ref, k, w)['value']:,}"  # noqa: E731
    dk = rg.wkey(c["reco_destination"])
    table = report.table
    L = [f"# Regional comparison: {s['horn'].upper()} {sample_label(s['sample'])}", "",
         *([f"Samples {' and '.join(s['sample'])} pooled: their test events combined at MC proportions, "
            "unit weights, one bootstrap over the pooled events.", ""] if len(s["sample"]) > 1 else []),
         f"Generated by `pcnumu/eval/compare.py render` from `summary.json` (schema `{s['schema']}`, "
         f"sha256 `{summary_sha[:16]}`, created {s['created']}); do not edit by hand.",
         "Values in percent. Brackets: central 68% paired event bootstrap interval "
         f"({s['bootstrap']['n_boot']} resamples, seed {s['bootstrap']['seed']}): finite-event uncertainty "
         "for these trained models, not training (seed-to-seed) variation. Unit event weights; MC entries, "
         "not physical yields. True-energy windows are lower-inclusive, upper-exclusive, in GeV.", "",
         "## Models", "",
         table(["Model", "Trial", "Seed", "Weighting", "Input noise"],
               [[m["label"], m["trial"], m["seed"], m["weight"]["name"] if m["weight"] else "none",
                 "yes" if m["input_noise"] else "none"] for m in s["provenance"]["models"]]),
         "", "r05/r06 (seed 0) vs r08/r09 (seed 1) differ in both weighting and seed. r07 repeats give the "
         "training-variation context; they are not error bars here.", "",
         "## Resolution [%]", "",
         table(["Model"] + [f"{txt(w)} (N={n(w)})" for w in c["resolution_windows"]],
               [[m] + [cell(get(s, m, "resolution", w)) for w in c["resolution_windows"]] for m in ms]),
         "", "## Bias [%]", "",
         table(["Model"] + [f"{txt(w)} (N={n(w)})" for w in c["bias_windows"]],
               [[m] + [cell(get(s, m, "bias", w)) for w in c["bias_windows"]] for m in ms]),
         "", f"## Migration into reconstructed {txt(c['reco_destination'])}", "",
         "Rate = m / N_S (source leakage into the window). Contribution = m / N_D (source share of the "
         "window); N_D counts every reconstructed-window event of any true energy and depends on the model. "
         "Contributions of the two sources add; rates do not.", "",
         table(["Model", "True source", "m", "N_S", "Rate [%]", "Contribution [%]", "N_D"],
               [[m, txt(w), get(s, m, "m_S", w)["value"], get(s, m, "N_S", w)["value"],
                 cell(get(s, m, "migration_rate", w)), cell(get(s, m, "contribution", w)),
                 s["results"][m][f"N_D|{dk}"]["value"]]
                for m in ms for w in c["migration_sources"]]),
         "", "## Companion tables", "",
         "### Ellipse fraction [%]", "",
         f"Frozen axes `{s['ellipse']['lookup']}` a = {s['ellipse']['a_percent']}%, b = {s['ellipse']['b_percent']}%, "
         f"calibrated on {s['ellipse']['calibration_population']} over {s['ellipse']['calibration_window']}. "
         "Reused here without regional recalibration, so fractions are not expected to be near 66%.", "",
         table(["Model"] + [f"{txt(w)} (N={n(w, 'ellipse_n')})" for w in c["ellipse_windows"]],
               [[m] + [cell(get(s, m, "ellipse_fraction", w)) for w in c["ellipse_windows"]] for m in ms]),
         "", "### Broad-region bias [%]", "",
         table(["Model"] + [txt(w) for w in c["resolution_windows"]],
               [[m] + [cell(get(s, m, "bias", w)) for w in c["resolution_windows"]] for m in ms]),
         "", f"### Overflow breakdown into reconstructed {txt(c['reco_destination'])}", "",
         table(["Model", "True source", "m", "N_S", "Rate [%]", "Contribution [%]", "Low-count flag"],
               [[m, txt(w), get(s, m, "m_S", w)["value"], get(s, m, "N_S", w)["value"],
                 cell(get(s, m, "migration_rate", w)), cell(get(s, m, "contribution", w)),
                 "yes" if get(s, m, "migration_rate", w)["bootstrap_limited"] else ""]
                for m in ms for w in c["migration_sources"][1:] + c["overflow_breakdown"]]),
         "", f"### Paired differences vs {ref} [percentage points]", "",
         "Same bootstrap resamples for both models; the interval is on the difference.", ""]
    hdr = [f"res {txt(w)}" for w in c["resolution_windows"]] + [f"bias {txt(w)}" for w in c["bias_windows"]]
    rows = [[m] + [cell(s["paired_diff_vs_reference"][m][f"resolution|{rg.wkey(w)}"]) for w in c["resolution_windows"]]
            + [cell(s["paired_diff_vs_reference"][m][f"bias|{rg.wkey(w)}"]) for w in c["bias_windows"]]
            for m in ms if m != ref]
    L += [table(["Model"] + hdr, rows), "", "## Checks", ""]
    L += [f"- {'pass' if ck['passed'] else 'FAIL'}: {ck['name']}" for ck in s["checks"]]
    L += ["", f"Code `{s['provenance']['code']['commit']}` (dirty: {s['provenance']['code']['dirty']}); "
          f"test-set fingerprint `{s['provenance']['test_fingerprint_sha256'][:12]}`; "
          f"rendered {datetime.datetime.now().isoformat(timespec='seconds')}.", ""]
    return "\n".join(L)


# ----- v2 (fine reco bins, oscillation) -----
YLIM_BINNED = (0.01, 100.0)  # percent; fixed for every case (decided 18 Nov) so all plots compare directly


def draw_binned(ax, s, S):
    """Per model: central contam only (Oscar, 18 Nov: bands omitted for clarity), oscillated bold and
    unoscillated light; bins with no source events are left blank (they live in comparison.md)."""
    e = np.asarray(s["cuts"]["reco_bins"], float)
    for i, m in enumerate(s["models"]):
        st = style.SERIES[i]
        for wt, lw, alpha in (("unosc", 1.0, 0.35), ("osc", 1.8, 1.0)):
            ents = [s["results"][m][rg.vkey("contam", wt, rg.wkey(S), rg.wkey(bw))] for bw in rg.reco_bin_windows(s["cuts"])]
            y = np.array([100 * x["value"] if x["band_method"] in ("bootstrap", "wilson_raw_counts_scaled") else np.nan
                          for x in ents])
            ax.stairs(y, e, baseline=None, color=st["color"], ls=st["ls"], lw=lw, alpha=alpha,
                      label=m if wt == "osc" else None)  # baseline=None: no drops to the floor beside gaps


# migration matrix: 0-1 underflow, 0.2 GeV to 3, 0.5 GeV to 6, then overflow (Linda and Oscar, 18 Nov)
MATRIX_EDGES = np.r_[0.0, np.arange(1.0, 3.0, 0.2).round(1), np.arange(3.0, 6.01, 0.5)]


def matrix_counts(t, p):
    """counts[true bin, reco bin]; below 0 goes to the first bin, >= 6 GeV to the overflow bin."""
    n = MATRIX_EDGES.size
    i, j = (np.searchsorted(MATRIX_EDGES, np.clip(x, 0, None), side="right") - 1 for x in (t, p))
    return np.bincount(i * n + j, minlength=n * n).reshape(n, n)


def matrix_figure(counts, horn, sample, d):
    """2x2 models, raw event counts per cell (Oscar, 18 Nov); overflow drawn as the 6-7 GeV strip."""
    e = np.r_[MATRIX_EDGES, 7.0]
    # linear z (Oscar, 18 Nov); the overflow corner would swamp it, so it saturates and its count is printed
    top = max(np.r_[h[:-1].ravel(), h[-1, :-1]].max() for h in counts.values())
    norm = Normalize(0, top)
    fig, axes = style.figure(ncols=2, nrows=2, size=(5.4, 5.0), sharex=True, sharey=True)
    for ax, (label, h) in zip(axes.flat, counts.items()):
        im = ax.pcolormesh(e, e, np.ma.masked_where(h == 0, h).T, norm=norm, rasterized=True)
        ax.plot([0, 6], [0, 6], ls="--", color=style.INK, lw=1)
        ax.axvline(6, color=style.MUTED, lw=0.8), ax.axhline(6, color=style.MUTED, lw=0.8)
        ticks = [0, 1, 2, 3, 4, 5, 6.5]
        ax.set_xticks(ticks, [*map(str, ticks[:-1]), r"$\geq$6"]), ax.set_yticks(ticks, [*map(str, ticks[:-1]), r"$\geq$6"])
        style.tag(ax, label)
        if h[-1, -1] > top:
            ax.text(6.5, 6.5, f"{h[-1, -1]:,}", ha="center", va="center", fontsize=8.5)
    style.header(axes[0, 1], "", f"{style.HORN[horn]} · {sample_label(sample)}")
    fig.supxlabel(style.E_TRUE, fontsize=15), fig.supylabel(style.E_RECO.replace("energy", "neutrino energy"), fontsize=15)
    fig.tight_layout()
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, extend="max").set_label("Events")
    style.save(fig, d, "migration_matrix", caption=(
        f"Migration matrix per model, {style.HORN[horn]} {sample_label(sample)} test events, unoscillated, unit "
        "weights, raw test-set event counts per cell (bins differ in width, so counts are per bin, not per GeV). Bins: 0-1 GeV, 0.2 GeV to 3 GeV, 0.5 GeV to 6 GeV, "
        "overflow >= 6 GeV (drawn 6-7 GeV). Empty cells blank; the overflow corner (both >= 6 GeV) is beyond the colour scale and its count is printed in it. Raw counts in migration_matrix.csv."))
    with open(os.path.join(d, "migration_matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "true_lo", "true_hi", "reco_lo", "reco_hi", "count"])
        hi = [*MATRIX_EDGES[1:], "inf"]
        for label, h in counts.items():
            for i, j in zip(*np.nonzero(h)):
                w.writerow([label, MATRIX_EDGES[i], hi[i], MATRIX_EDGES[j], hi[j], int(h[i, j])])


def cmd_matrix(a):
    if len(MODEL_SETS[a.models]["models"]) != 4:
        sys.exit("the migration-matrix figure is a 2x2 grid: 4-model sets only")
    models = resolve_models(a.horn, a.runs_root, a.models)
    ref, _ = load_all(models, "123")
    style.use()
    for sample in ("1", "2", "3", "23"):
        d = os.path.join(a.out_dir, a.horn, f"s{sample}")
        if not os.path.isdir(d):
            sys.exit(f"{d} missing: run compare.py regional first")
        sel = np.isin(ref["smp"], list(sample))
        t = ref["true"]["trueE"][sel]
        counts = {m["label"]: matrix_counts(t, m["pred_all"]["trueE"][sel]) for m in models}
        assert all(h.sum() == t.size for h in counts.values())
        matrix_figure(counts, a.horn, sample, d)
        print(f"matrix {d}")


def contamination_figure(s, d):
    c = s["cuts"]
    fig, grid = style.figure(ncols=2, nrows=2, size=(6.4, 3.4), sharex="col",
                             gridspec_kw=dict(height_ratios=(4, 1), hspace=0.06))
    for ax, S in zip(grid[0], c["migration_sources"]):
        draw_binned(ax, s, S)
        ax.set_xlim(c["reco_bins"][0], c["reco_bins"][-1])
        ax.set_yscale("log")
        ax.set_ylim(*YLIM_BINNED)
        style.header(ax, "", f"{style.HORN[s['horn']]} · {sample_label(s['sample'])}")
        style.labels(ax, None, f"Fraction of reco bin with {tex(S)} [%]")
        ax.tick_params(labelbottom=False)
    # denominator of every point: all events per reco bin (reference model, raw test counts, per 0.2 GeV since the
    # bins widen above 2.4 GeV), in its own strip so the low-energy rise reads as a small denominator (Oscar, 24 Nov)
    ref, e = s["reference_model"], np.asarray(c["reco_bins"], float)
    N = np.array([s["results"][ref][rg.vkey("K", "-", "-", rg.wkey(bw))]["value"] for bw in rg.reco_bin_windows(c)])
    N = N * 0.2 / np.diff(e) / 1e3
    for ax in grid[1]:
        ax.stairs(N, e, fill=True, color=style.MUTED, alpha=0.3, lw=0)
        ax.set_ylim(0, 1.25 * N.max())
        ax.yaxis.set_major_locator(MaxNLocator(2))
        style.labels(ax, style.E_RECO, "$10^3$ events\n/ 0.2 GeV")
        ax.text(0.985, 0.9, f"all events in the bin ({ref}, unosc.): the denominator", transform=ax.transAxes,
                fontsize=8.5, color=style.MUTED, ha="right", va="top")
    grid[0, 0].legend(loc="upper left", ncol=2, fontsize=9, handlelength=2.2, columnspacing=1.0, labelspacing=0.3,
                      frameon=False)
    key = [Line2D([], [], color=style.INK, lw=1.8), Line2D([], [], color=style.INK, lw=1.0, alpha=0.35)]
    grid[0, 1].legend(key, ["oscillated (Asimov Z)", "unoscillated"], loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.06)
    style.save(fig, d, "contamination", caption=(
        f"Fraction of each reconstructed-energy bin whose true energy is in the source range (left 4-6 GeV, "
        f"right >= 6 GeV), per model, {style.HORN[s['horn']]} {sample_label(s['sample'])} test events; bold "
        "oscillated at Asimov Z, light unoscillated. MC statistical uncertainties are omitted for clarity; bins "
        "with no source events are left blank (intervals and upper limits in comparison.md). Lower strip: all "
        f"test events per 0.2 GeV of reco energy for {s['reference_model']} (thousands, raw counts, unoscillated), "
        "the denominator of every point; where it is small, a few source events give a high fraction. "
        f"{CAVEAT} Truth population: {s['truth_population']['status']}."))


def fmt_small(v):
    return f"{v:.2f}" if abs(v) >= 0.1 else f"{v:.3g}"


def fmt_pct(x):
    """A stored fraction as percent; None (undefined, e.g. an empty window) as 'undefined'."""
    return "undefined" if x is None else fmt_small(100 * x)


def binned_cell(e):
    """Contam as shown in tables: value [band], '< limit' for empty bins, † for 1-9 source events."""
    if e["band_method"] == "undefined":
        return "undefined"
    if e["band_method"] == "upper_limit_84":
        return f"< {fmt_small(100 * e['upper84'])}"
    lo, hi = e["band68"] if e["band68"] and None not in e["band68"] else (None, None)
    band = f" [{fmt_small(100 * lo)}, {fmt_small(100 * hi)}]" if lo is not None else ""
    return fmt_small(100 * e["value"]) + band + ("†" if e["bootstrap_limited"] else "")


def render_md_v2(s, summary_sha):
    c, ms, ref, R = s["cuts"], s["models"], s["reference_model"], s["results"]
    table = report.table
    n = lambda w, k="n": f"{R[ref][f'{k}|{rg.wkey(w)}']['value']:,}"  # noqa: E731
    hk, all_k = rg.wkey(c["headline_destination"]), rg.wkey(c["migration_all"])
    srcs, wts = c["migration_sources"] + [c["migration_all"]], ("unosc", "osc")
    tp = s["truth_population"]
    stat = lambda name, metric, wins, nk="n": ["", f"## {name}", "", table(  # noqa: E731
        ["Model"] + [f"{txt(w)} (N={n(w, nk)})" for w in wins], [[m] + [cell(get(s, m, metric, w)) for w in wins] for m in ms])]
    L = [f"# Regional comparison v2: {s['horn'].upper()} {sample_label(s['sample'])}", "",
         f"Generated by `pcnumu/eval/compare.py render` from `summary.json` (sha256 `{summary_sha[:16]}`, created "
         f"{s['created']}); do not edit by hand. {s['caveat']} Truth population: **{tp['status']}**"
         + ("" if tp["status"] == "verified" else " (oscillated numbers not for use outside the group yet)") + ".",
         f"Percent; brackets = 68% paired-bootstrap interval ({s['bootstrap']['n_boot']} resamples); † = fewer than "
         f"{s['display']['low_count']} source events (Wilson band on raw counts); '< x' = no source events, 84% upper "
         "limit. Resolution, bias and ellipse use the unoscillated test spectrum.", "", "## Models", "",
         table(["Model", "Trial", "Scorecard", "Seed", "Weighting"],
               [[m["label"], m["trial"], os.path.relpath(os.path.dirname(m["scorecard"]), RUNS_ROOT), m["seed"],
                 (m["weight"] or {}).get("name", "none")] for m in s["provenance"]["models"]])]
    L += stat("Resolution [%]", "resolution", c["resolution_windows"]) + stat("Bias [%]", "bias", c["bias_windows"]) \
        + stat("Ellipse fraction [%]", "ellipse_fraction", c["ellipse_windows"], "ellipse_n")
    for dest, label in ((c["headline_destination"], "headline"), (c["legacy_destination"], "legacy v1 window")):
        dk = rg.wkey(dest)
        L += ["", f"## Feed-down into reco {txt(dest)} ({label}) [%]", "", table(
            ["Model"] + [f"{txt(S)} {wt}" for S in srcs for wt in wts] + [f"k {txt(S)}" for S in srcs],
            [[m] + [cell(R[m][rg.vkey("window", wt, rg.wkey(S), dk)]) for S in srcs for wt in wts]
             + [R[m][rg.vkey("window", "unosc", rg.wkey(S), dk)]["k"] for S in srcs] for m in ms])]
    P, sens = s["paired_diff_vs_reference"], s["oscillation_sensitivity"]
    L += ["", f"## Difference vs {ref}, reco {txt(c['headline_destination'])} [percentage points]", "", table(
        ["Model"] + [f"{txt(S)} {wt}" for S in srcs for wt in wts],
        [[m] + [cell(P[m][rg.vkey("window", wt, rg.wkey(S), hk)]) for S in srcs for wt in wts] for m in ms if m != ref])]
    L += ["", f"## Oscillation-point sensitivity, reco {txt(c['headline_destination'])}, all sources [%] "
              "(point values)", "", table(
        ["Model", "Asimov Z"] + list(sens),
        [[m, fmt_pct(R[m][rg.vkey("window", "osc", all_k, hk)]["value"])]
         + [fmt_pct(sens[x][m]) for x in sens] for m in ms])]
    for S in c["migration_sources"]:
        sk = rg.wkey(S)
        L += ["", f"## Fraction of each reco bin with true {txt(S)} [%]: oscillated [band] (unoscillated) k/K", "",
              table(["Reco bin (GeV)"] + ms, [[bk] + [
                  f"{binned_cell(R[m][rg.vkey('contam', 'osc', sk, bk)])} "
                  f"({binned_cell(R[m][rg.vkey('contam', 'unosc', sk, bk)])}) "
                  f"{R[m][rg.vkey('k', '-', sk, bk)]['value']}/{R[m][rg.vkey('K', '-', '-', bk)]['value']}"
                  for m in ms] for bk in [rg.wkey(bw) for bw in rg.reco_bin_windows(c)]])]
    L += ["", "## Checks", ""] + [f"- {'pass' if ck['passed'] else 'FAIL'}: {ck['name']}" for ck in s["checks"]]
    L += ["", f"Code `{s['provenance']['code']['commit']}` (dirty: {s['provenance']['code']['dirty']}); "
              f"test-set fingerprint `{s['provenance']['test_fingerprint_sha256'][:12]}`.", ""]
    return "\n".join(L)


def contribution_block_figure(s, d, ylim):
    """v1-style stacked contribution (Oscar, 23 Nov): share of a reco window's events with true 4-6 GeV and >= 6 GeV,
    one block per model (not binned in reco energy), for the headline and legacy windows; left unoscillated, right
    oscillated. The stack total must equal the stored all-sources (>= 4 GeV) value; its 68% interval is drawn."""
    c, R = s["cuts"], s["results"]
    x = np.arange(len(s["models"]))
    names = []
    for dest in (c["headline_destination"], c["legacy_destination"]):
        dk = rg.wkey(dest)
        lim = ylim[dk]
        fig, axes = style.figure(ncols=2, size=(max(7.0, 0.95 * len(x) + 2.0), 6))
        for ax, wt in zip(axes, ("unosc", "osc")):
            bottom = np.zeros(len(x))
            for j, S in enumerate(c["migration_sources"]):
                v = np.array([np.nan_to_num(pct(R[m][rg.vkey("window", wt, rg.wkey(S), dk)])[0]) for m in s["models"]])
                ax.bar(x, v, bottom=bottom, width=0.6, color=style.BARS[j], edgecolor="black", linewidth=0.85,
                       label=tex(S), zorder=2)
                for i, (b0, h) in enumerate(zip(bottom, v)):
                    if h > 0.06 * lim[wt][1]:
                        ax.text(i, b0 + h / 2, f"{h:.1f}", ha="center", va="center", fontsize=10, color="white")
                bottom = bottom + v
            tot = np.array([pct(R[m][rg.vkey("window", wt, rg.wkey(c["migration_all"]), dk)]) for m in s["models"]])
            assert np.allclose(bottom, np.nan_to_num(tot[:, 0]), rtol=0, atol=1e-9), "stack total != >=4 GeV value"
            e = np.isfinite(tot[:, 1])
            ax.errorbar(x[e], tot[e, 0], yerr=[tot[e, 0] - tot[e, 1], tot[e, 2] - tot[e, 0]], fmt="none",
                        ecolor="black", elinewidth=1, capsize=3, zorder=3, label=f"Total {tex(c['migration_all'])}, 68% interval")
            ax.set_xticks(x, s["models"], rotation=30 if len(x) > 5 else 0, ha="right" if len(x) > 5 else "center")
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax.set_xlim(-0.6, len(x) - 0.4)
            ax.set_ylim(*lim[wt])
            style.header(ax, "Unoscillated" if wt == "unosc" else "Oscillated (Asimov Z)",
                         f"{style.HORN[s['horn']]} · {sample_label(s['sample'])}")
        axes[0].set_ylabel(f"Fraction of {tex(dest, 'reco')} events [%]", loc="top")
        axes[0].legend(loc="upper left", fontsize=10)
        fig.tight_layout()
        name = f"migration_contribution_reco{dk}"
        style.save(fig, d, name, caption=(
            f"Share of all {style.HORN[s['horn']]} {sample_label(s['sample'])} test events reconstructed in "
            f"{txt(dest)} GeV whose true energy is 4-6 GeV (blue) or >= 6 GeV (red), per model; left unit weights "
            "(unoscillated), right weighted by P(nu_mu->nu_mu) at Asimov Z. Error bar: central 68% paired event "
            f"bootstrap interval ({s['bootstrap']['n_boot']} resamples) on the >= 4 GeV total; finite test events only, "
            f"not training-seed variation. Reference model {s['reference_model']}. {CAVEAT}"))
        names.append(name)
    return names


def contribution_block_ylim(loaded):
    """{reco window: {weighting: (0, top)}}, shared by every folder rendered together."""
    c = loaded[0][1]["cuts"]
    return {rg.wkey(d): {wt: _block_ylim(loaded, wt, d) for wt in ("unosc", "osc")}
            for d in (c["headline_destination"], c["legacy_destination"])}


def _block_ylim(loaded, wt, dest):
    tops = []
    for _, s, _ in loaded:
        c = s["cuts"]
        for m in s["models"]:
            v = pct(s["results"][m][rg.vkey("window", wt, rg.wkey(c["migration_all"]), rg.wkey(dest))])
            tops.append(np.nanmax([v[0], v[2]]))
    return 0.0, max(max(tops), 1e-9) * 1.35


def render_v2(loaded):
    style.use()
    sp = plot_specs(loaded[0][1]["cuts"])
    shared = {name: limits([series(s, metric, windows, nm) for _, s, _ in loaded], zero)
              for name, _, _, metric, windows, nm, zero in sp}
    shared["contribution_block"] = contribution_block_ylim(loaded)
    for d, s, sha in loaded:
        for name, title, ylabel, metric, windows, nm, zero in sp:
            grouped(s, d, name, title, ylabel, series(s, metric, windows, nm), shared[name], zero)
        contamination_figure(s, d)
        contribution_block_figure(s, d, shared["contribution_block"])
        with open(os.path.join(d, "comparison.md"), "w") as f:
            f.write(render_md_v2(s, sha))
        print(f"rendered {d}")


def cmd_render(a):
    loaded = []
    for d in a.dirs:
        raw = open(os.path.join(d, "summary.json"), "rb").read()
        loaded.append((d, json.loads(raw), hashlib.sha256(raw).hexdigest()))
    if len({s["sample"] for _, s, _ in loaded}) > 1:
        sys.exit("pass folders of one sample only (shared scales are per sample)")
    if len({rg.has_bins(s["cuts"]) for _, s, _ in loaded}) > 1:
        sys.exit("pass folders of one cut set only (v1 and v2 summaries render differently)")
    if rg.has_bins(loaded[0][1]["cuts"]):
        return render_v2(loaded)
    style.use()
    sp = plot_specs(loaded[0][1]["cuts"])
    shared = {name: limits([series(s, metric, windows, nm) for _, s, _ in loaded], zero)
              for name, _, _, metric, windows, nm, zero in sp}
    tops = [max(np.nanmax(np.r_[t[:, 0], t[:, 2]]), 1e-9) for _, s, _ in loaded for t in [contribution_values(s)[1]]]
    shared["migration_contribution"] = (0.0, max(tops) * 1.45)
    for d, s, sha in loaded:
        for name, title, ylabel, metric, windows, nm, zero in sp:
            grouped(s, d, name, title, ylabel, series(s, metric, windows, nm), shared[name], zero)
        contribution_plot(s, d, shared["migration_contribution"])
        with open(os.path.join(d, "comparison.md"), "w") as f:
            f.write(render_md(s, sha))
        print(f"rendered {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("runs", help="like-for-like metrics of any runs")
    p.add_argument("--run", action="append", required=True, help="LABEL|RESULT_CSV or LABEL|CONFIG|SAMPLE")
    p.add_argument("--out-dir", required=True, help="fresh output directory; refuses an existing directory")
    p.set_defaults(fn=cmd_runs)
    p = sp.add_parser("regional", help="paired regional comparison of one model set (default r05/r06/r08/r09)")
    p.add_argument("--horn", required=True, choices=["fhc", "rhc"])
    p.add_argument("--sample", required=True, choices=["1", "2", "3", "23"],
                   help="one sample, or 23 for samples 2 and 3 pooled")
    p.add_argument("--out-dir", required=True, help="version directory, e.g. pcnumu-analysis/studies/YYYYMMDD_regional-comparison-v2")
    p.add_argument("--runs-root", default=RUNS_ROOT)
    p.add_argument("--models", choices=sorted(MODEL_SETS), default=DEFAULT_SET,
                   help="model set (MODEL_SETS); the first-listed reference gets the paired differences")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--cuts", choices=sorted(rg.CUT_SETS), default="v1",
                   help="v1 = the 16 Nov pilot (default, reproduces v1); v2 = fine reco bins + oscillation")
    p.add_argument("--v1-dir", default=V1_DIR, help="v2 only: v1 version directory to reproduce exactly")
    p.add_argument("--truth-status", default="unverified", choices=["unverified", "verified"],
                   help="v2 only: has Oscar verified the exporter's truth selection (nu_mu CC only)?")
    p.add_argument("--truth-evidence", default="", help="v2 only: where the truth-selection evidence is")
    p.set_defaults(fn=cmd_regional)
    p = sp.add_parser("render", help="plots and comparison.md from regional summary.json files")
    p.add_argument("dirs", nargs="+", help="folders holding summary.json (same sample, FHC and/or RHC)")
    p.set_defaults(fn=cmd_render)
    p = sp.add_parser("matrix", help="migration matrices (2x2 models) into an existing regional version directory")
    p.add_argument("--horn", required=True, choices=["fhc", "rhc"])
    p.add_argument("--out-dir", required=True, help="version directory holding <horn>/s<sample>/")
    p.add_argument("--runs-root", default=RUNS_ROOT)
    p.add_argument("--models", choices=sorted(MODEL_SETS), default=DEFAULT_SET,
                   help="model set (MODEL_SETS); the first-listed reference gets the paired differences")
    p.set_defaults(fn=cmd_matrix)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
