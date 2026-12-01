#!/usr/bin/env python
"""Paired FHC regional comparison and Linda's numerical model-comparison table for the R13 batch
and R08-R12 controls.

Uses pcnumu.core.regional, pcnumu.core.oscillation, pcnumu.core.style, and pcnumu.eval.compare
directly (no re-implemented metrics). Verifies identical test-set fingerprint and scorecard
reproduction for every model before writing outputs. Refuses to overwrite OUT_DIR.

Checkpoint conventions (pre-registered before R13 training):
  - Early-stopped controls (r08): saved `scorecard/` (best_model).
  - Flattening & cosine fixed-length runs (r08-50ep, cosFG-50ep, flat-ext, s1none seeds 1-3,
    s1none-100ep, s1none-lin-P50-a0.5): `picks/scorecard_smoothed` (primary).
    For s1none-100ep we also include `picks/scorecard_raw` (ep 71) to check late-epoch behaviour.
  - Sampler runs (B2n, P25-a0.5 seeds 1-3): `picks/scorecard_replay_r08` (pre-registered primary),
    plus `picks/scorecard_smoothed` included as secondary check for P25-a0.5 seeds 1-3.
  - r10_cos-flipgreen-50ep seeds 2-4 are included automatically if their `picks/scorecard_smoothed`
    exists.

Usage:
    CUDA_VISIBLE_DEVICES= python -I pcnumu/studies/20261130_r13-comparison/run_r13_comparison.py OUT_DIR
"""
import argparse
import csv
import datetime
import json
import os
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from pcnumu.core import data, oscillation as osc, regional as rg, report, style  # noqa: E402
from pcnumu.core.metrics import ellipse_axes, inside_ellipse, relative_error  # noqa: E402
from pcnumu.eval import compare  # noqa: E402

RUNS_ROOT = compare.RUNS_ROOT
SAMPLES = ("3", "2", "23", "1")  # S3 first (priority)
N_BOOT = 500
SEED = 20261116

# (label, trial_rel, scorecard_rel, group_for_seed_summary)
BASE_MODELS = [
    ("r08", "r08_per-sample-flat", "scorecard", None),
    ("r08-50ep", "r11/r11_r08-50ep", "picks/scorecard_smoothed", None),
    ("cosFG-50ep s1", "r10/r10_cos-flipgreen-50ep", "picks/scorecard_smoothed", "cosFG-50ep (smoothed)"),
    ("B2n (r08-rep)", "r11/r11_sampler-B2n", "picks/scorecard_replay_r08", None),
    ("flat-ext", "r12/r12_flat-ext", "picks/scorecard_smoothed", None),
    ("s1none s1", "r12/r12_flat-ext-s1none", "picks/scorecard_smoothed", "s1none 50ep (smoothed)"),
    ("s1none s2", "r13/r13_s1none-seed2", "picks/scorecard_smoothed", "s1none 50ep (smoothed)"),
    ("s1none s3", "r13/r13_s1none-seed3", "picks/scorecard_smoothed", "s1none 50ep (smoothed)"),
    ("s1none-100ep (sm)", "r13/r13_s1none-100ep", "picks/scorecard_smoothed", None),
    ("s1none-100ep (raw)", "r13/r13_s1none-100ep", "picks/scorecard_raw", None),
    ("s1none-P50-a0.5", "r13/r13_s1none-lin-P50-a0.5", "picks/scorecard_smoothed", None),
    ("P25-a0.5 s1 (r08-rep)", "r12/r12_b2n-lin-P25-a0.5", "picks/scorecard_replay_r08", "P25-a0.5 (replay_r08, primary)"),
    ("P25-a0.5 s2 (r08-rep)", "r13/r13_b2n-lin-P25-a0.5-seed2", "picks/scorecard_replay_r08", "P25-a0.5 (replay_r08, primary)"),
    ("P25-a0.5 s3 (r08-rep)", "r13/r13_b2n-lin-P25-a0.5-seed3", "picks/scorecard_replay_r08", "P25-a0.5 (replay_r08, primary)"),
    ("P25-a0.5 s1 (sm)", "r12/r12_b2n-lin-P25-a0.5", "picks/scorecard_smoothed", "P25-a0.5 (smoothed, secondary)"),
    ("P25-a0.5 s2 (sm)", "r13/r13_b2n-lin-P25-a0.5-seed2", "picks/scorecard_smoothed", "P25-a0.5 (smoothed, secondary)"),
    ("P25-a0.5 s3 (sm)", "r13/r13_b2n-lin-P25-a0.5-seed3", "picks/scorecard_smoothed", "P25-a0.5 (smoothed, secondary)"),
]

OPTIONAL_R10_SEEDS = [
    ("cosFG-50ep s2", "r10/r10_cos-flipgreen-50ep-seed2", "picks/scorecard_smoothed", "cosFG-50ep (smoothed)"),
    ("cosFG-50ep s3", "r10/r10_cos-flipgreen-50ep-seed3", "picks/scorecard_smoothed", "cosFG-50ep (smoothed)"),
    ("cosFG-50ep s4", "r10/r10_cos-flipgreen-50ep-seed4", "picks/scorecard_smoothed", "cosFG-50ep (smoothed)"),
]


def build_model_list():
    models = []
    for item in BASE_MODELS:
        models.append(item)
        if item[0] == "cosFG-50ep s1":
            for opt in OPTIONAL_R10_SEEDS:
                sc = os.path.join(RUNS_ROOT, opt[1], "fhc", opt[2], "scorecard.json")
                if os.path.exists(sc):
                    models.append(opt)
    return models


def run_sample(sample, models, ref, id_scan, axes, cuts, out_root):
    sel = np.isin(ref["smp"], list(sample))
    t, tmu = ref["true"]["trueE"][sel], ref["true"]["trueLepE"][sel]
    a_pct, b_pct = axes["a_percent"], axes["b_percent"]

    checks = [dict(name="0 alignment and provenance", passed=True,
                   detail=dict(fingerprint=ref["fp"], **id_scan))]
    checks += [compare.legacy_check(mod, ref["smp"], ref["true"], axes, k)
               for mod in models for k in sample]

    events = {}
    for mod in models:
        p, pmu = mod["pred_all"]["trueE"][sel], mod["pred_all"]["trueLepE"][sel]
        r, rmu = relative_error(p, t), relative_error(pmu, tmu)
        events[mod["label"]] = dict(p=p, r=r, inside=inside_ellipse(100 * r, 100 * rmu, a_pct, b_pct))

    weights = dict(unosc=np.ones(t.size), osc=osc.p_mumu(t, osc.ASIMOV_Z, antineutrino=False, matter=True))
    point = {label: rg.model_metrics(t, e["r"], e["inside"], e["p"], cuts, weights)
             for label, e in events.items()}
    checks += rg.count_checks(point, t, cuts)

    # Oscillation sanity check
    w = weights["osc"]
    checks.append(dict(name="7 oscillation weights finite and in [0, 1]",
                       passed=bool(np.all(np.isfinite(w)) and w.min() >= 0 and w.max() <= 1 + 1e-9),
                       detail=dict(min=float(w.min()), max=float(w.max()), mean=float(w.mean()))))
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise RuntimeError(f"Sample {sample} checks failed: {json.dumps(failed, indent=2, default=str)}")

    reps = rg.paired_bootstrap(
        t, events, N_BOOT, SEED, cuts, weights=weights,
        progress=lambda i: print(f"  s{sample} bootstrap {i}/{N_BOOT}", flush=True),
    )
    ref_label = "r08-50ep"
    results, paired = rg.summarise(point, reps, ref_label, cuts)

    data_path = models[0]["cfg"]["data_path"]
    summary = dict(
        schema=compare.REGIONAL_SCHEMA_V2,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        horn="fhc", sample=sample, model_set="r13-comparison", reference_model=ref_label,
        models=[m["label"] for m in models],
        cuts=cuts, units="fractions (display x100 as percent)",
        weights="unit event weights; 'osc' weights by P(nu_mu -> nu_mu) at Asimov Z (NOvA 2024 best fit)",
        bootstrap=dict(n_boot=N_BOOT, seed=SEED, interval="central 68% of defined replicates",
                       meaning="finite-event uncertainty conditional on trained checkpoints; not seed spread"),
        ellipse=dict(lookup=axes["frozen_as"], a_percent=a_pct, b_percent=b_pct, provisional=False),
        oscillation=dict(point=osc.ASIMOV_Z, antineutrino=False, matter=True),
        truth_population=dict(status="unverified", evidence=""),
        provenance=dict(
            code=data.code_version(),
            code_sha256=data.code_hashes(os.path.abspath(__file__), compare.__file__),
            dataset=dict(path=data_path),
            test_fingerprint_sha256=ref["fp"], id_scan=id_scan,
            models=[dict(label=m["label"], trial=m["trial"], scorecard=m["scorecard_path"],
                         scorecard_sha256=m["scorecard_sha256"], model_dir=m["model_dir"],
                         seed=m["cfg"].get("seed"),
                         best_epoch=m["scorecard"]["training"]["best_epoch"],
                         pick_rule=m["scorecard"]["training"].get("pick", {}).get("rule", "best_model"))
                    for m in models],
        ),
        results=results, paired_diff_vs_reference=paired, checks=checks,
    )
    out = os.path.join(out_root, "fhc", f"s{sample}")
    os.makedirs(out, exist_ok=False)
    report.write_json(os.path.join(out, "summary.json"), summary, sidecar=True)
    report.write_json(os.path.join(out, "checks.json"), checks)
    render_sample_plots(summary, out)
    print(f"Finished FHC s{sample}", flush=True)
    return sample, summary


PRIMARY_MODELS = [
    "r08", "r08-50ep", "cosFG-50ep s1", "B2n (r08-rep)", "flat-ext",
    "s1none s1", "s1none s2", "s1none s3",
    "s1none-100ep (sm)", "s1none-100ep (raw)", "s1none-P50-a0.5",
    "P25-a0.5 s1 (r08-rep)", "P25-a0.5 s2 (r08-rep)", "P25-a0.5 s3 (r08-rep)",
]

SEED_MODELS = [
    "cosFG-50ep s1", "cosFG-50ep s2", "cosFG-50ep s3", "cosFG-50ep s4",
    "s1none s1", "s1none s2", "s1none s3",
    "P25-a0.5 s1 (r08-rep)", "P25-a0.5 s2 (r08-rep)", "P25-a0.5 s3 (r08-rep)",
]


def subset_summary(summary, keep_models):
    """Filter a saved regional summary to a clean ordered model subset (preserving exact values)."""
    keep = [m for m in keep_models if m in summary["results"]]
    ref = summary["reference_model"] if summary["reference_model"] in keep else keep[0]
    return dict(
        summary,
        models=keep,
        reference_model=ref,
        results={m: summary["results"][m] for m in keep},
        provenance=dict(
            summary["provenance"],
            models=[m for m in summary["provenance"]["models"] if m["label"] in keep],
        ),
    )


def render_sample_plots(summary, out):
    """Canonical vertical grouped/stacked bar plots: ALWAYS Model on x-axis, metric on y-axis."""
    style.use()
    os.makedirs(out, exist_ok=True)
    c = summary["cuts"]
    sname = compare.sample_label(summary["sample"])
    for name, title, ylabel, metric, windows, count, zero in compare.plot_specs(c):
        ss = compare.series(summary, metric, windows, count)
        caption = (
            f"{title} for FHC {sname} test events (unoscillated, unit weights; fingerprint "
            f"{summary['provenance']['test_fingerprint_sha256'][:12]}). Models on x-axis, metric on y-axis, "
            "coloured per true-energy window with 2-decimal labels and 68% paired bootstrap error bars "
            f"({summary['bootstrap']['n_boot']} resamples; finite-test-event stats only, not seed spread). "
            "All r08-r13 runs are no-noise; sampler runs use pre-registered replay_r08 primary picks "
            "(sampler caveats apply)."
        )
        compare.grouped(summary, out, name, title, ylabel, ss, compare.limits([ss], zero), zero,
                        labeled=True, caption=caption)
    loaded = [(out, summary, None)]
    compare.contribution_block_figure(summary, out, compare.contribution_block_ylim(loaded))


def fmt_val(ent, signed=False):
    v = 100.0 * ent["value"]
    se = 50.0 * (ent["hi68"] - ent["lo68"])
    if signed:
        return f"{v:+.2f} ± {se:.2f}"
    return f"{v:.2f} ± {se:.2f}"


def write_comparison_tables(summaries, model_specs, out_root):
    """Write Linda's numerical model-comparison table (MD + CSV) including seed-aggregated mean ± SD."""
    group_map = {label: grp for label, _, _, grp in model_specs}
    # Metric columns: (col_header, key, signed)
    hk = rg.wkey(summaries["3"]["cuts"]["headline_destination"])
    all_src = rg.wkey(summaries["3"]["cuts"]["migration_all"])
    ge6_src = rg.wkey(summaries["3"]["cuts"]["migration_sources"][1])
    COLS = [
        ("Res 1–3 ↓", "resolution|1-3", False),
        ("Res 3–6 ↓", "resolution|3-6", False),
        ("Bias 1–1.5 →0", "bias|1-1.5", True),
        ("Bias 2.5–3 →0", "bias|2.5-3", True),
        ("Ellipse 1–3 ↑", "ellipse_fraction|1-3", False),
        ("Ellipse 3–6 ↑", "ellipse_fraction|3-6", False),
        ("FD ≥4 unosc ↓", rg.vkey("window", "unosc", all_src, hk), False),
        ("FD ≥4 osc ↓", rg.vkey("window", "osc", all_src, hk), False),
        ("FD ≥6 osc ↓", rg.vkey("window", "osc", ge6_src, hk), False),
    ]

    md = [
        "# R13 Numerical Model-Comparison Table (FHC)",
        "",
        "All models evaluated on the identical frozen FHC `training_v3` test set "
        f"(fingerprint `{summaries['3']['provenance']['test_fingerprint_sha256'][:12]}`). "
        "All units are **percent [%]**. Better direction marked in each header (`↓` lower, `↑` higher, `→0` closer to zero).",
        "",
        "- **Per-model ±:** half the central 68% paired bootstrap interval (500 event resamples; finite-test-event stats only, not seed spread).",
        "- **Seed-summary ±:** empirical sample standard deviation (`ddof=1`) across seeds (true run-to-run spread).",
        "- **Checkpoint conventions:** `s1none` / flattening / cosine runs use `smoothed` (primary; `s1none-100ep` also shows `raw` ep 71); "
        "`P25-a0.5` seeds 1–3 and `B2n` use **pre-registered `replay_r08`** (primary), with `P25-a0.5 (smoothed)` shown as secondary.",
        f"- **Caveats:** All r08–r13 runs are FHC, no-noise (under the temporary exception). Sampler runs: matched validation, fixed epochs, no early stop. {compare.CAVEAT}",
        "",
    ]

    csv_rows = []
    for sample in SAMPLES:
        s = summaries[sample]
        sname = compare.sample_label(sample)
        meta_by_label = {m["label"]: m for m in s["provenance"]["models"]}
        md += [f"## {sname}", ""]

        # Seed-aggregated summary table first
        groups_ordered = []
        for _, _, _, g in model_specs:
            if g and g not in groups_ordered:
                groups_ordered.append(g)
        md += ["### Seed-aggregated summary (mean ± sample SD across seeds)", ""]
        hdr_s = ["Family", "N seeds", "Epochs (picked)"] + [c[0] for c in COLS]
        rows_s = []
        for grp in groups_ordered:
            members = [m for m in s["models"] if group_map.get(m) == grp]
            if len(members) < 2:
                continue
            eps = ",".join(str(meta_by_label[m]["best_epoch"]) for m in members)
            row = [grp, str(len(members)), eps]
            for _, key, signed in COLS:
                vals = np.array([100.0 * s["results"][m][key]["value"] for m in members])
                mean, sd = float(vals.mean()), float(vals.std(ddof=1))
                row.append(f"{mean:+.2f} ± {sd:.2f}" if signed else f"{mean:.2f} ± {sd:.2f}")
            rows_s.append(row)
        md += [report.table(hdr_s, rows_s), ""]

        # Full per-model table
        md += ["### Per-model & per-seed values (value ± 68% bootstrap half-width)", ""]
        hdr = ["Model", "Seed", "Epoch", "Pick rule"] + [c[0] for c in COLS]
        rows = []
        for m in s["models"]:
            pm = meta_by_label[m]
            r = [m, str(pm["seed"]), str(pm["best_epoch"]), pm["pick_rule"]]
            csv_r = dict(sample=sample, model=m, trial=pm["trial"], seed=pm["seed"],
                         epoch=pm["best_epoch"], pick_rule=pm["pick_rule"])
            for col_name, key, signed in COLS:
                ent = s["results"][m][key]
                r.append(fmt_val(ent, signed=signed))
                csv_r[key] = round(100.0 * ent["value"], 4)
                csv_r[key + "_se68"] = round(50.0 * (ent["hi68"] - ent["lo68"]), 4)
            rows.append(r)
            csv_rows.append(csv_r)
        md += [report.table(hdr, rows), ""]

    with open(os.path.join(out_root, "model_comparison_table.md"), "w") as f:
        f.write("\n".join(md))
    if csv_rows:
        with open(os.path.join(out_root, "model_comparison_table.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    ap.add_argument("--tables-only", action="store_true",
                    help="Build tables and top-level provenance from existing fhc/s*/summary.json")
    ap.add_argument("--rerender-from",
                    help="Render Model-on-x grouped plots (primary + seeds views) and tables into a fresh OUT_DIR "
                         "from existing SRC_DIR/fhc/s*/summary.json without recomputing bootstraps")
    args = ap.parse_args()
    out_root = os.path.abspath(args.out_dir)
    model_specs = build_model_list()
    if args.rerender_from:
        if os.path.exists(out_root):
            sys.exit(f"Refusing to overwrite {out_root}")
        src_root = os.path.abspath(args.rerender_from)
        summaries = {}
        src_hashes = {}
        for smp in SAMPLES:
            sp = os.path.join(src_root, "fhc", f"s{smp}", "summary.json")
            src_hashes[sp] = data.sha256_file(sp)
            summaries[smp] = json.load(open(sp))
        os.makedirs(out_root)
        for view_name, keep in (("primary", PRIMARY_MODELS), ("seeds", SEED_MODELS)):
            for smp in SAMPLES:
                sub = subset_summary(summaries[smp], keep)
                render_sample_plots(sub, os.path.join(out_root, view_name, "fhc", f"s{smp}"))
            print(f"Rendered {view_name} view (Model on x-axis) for all samples", flush=True)
        write_comparison_tables(summaries, model_specs, out_root)
        s3 = summaries["3"]
        report.write_json(os.path.join(out_root, "provenance.json"), dict(
            script=os.path.abspath(__file__),
            code=data.code_version(),
            code_hashes=data.code_hashes(os.path.abspath(__file__), compare.__file__),
            command=shlex.join([sys.executable, "-I"] + sys.argv),
            created=datetime.datetime.now().isoformat(timespec="seconds"),
            source_summaries_sha256=src_hashes,
            test_fingerprint_sha256=s3["provenance"]["test_fingerprint_sha256"],
            views=dict(primary=PRIMARY_MODELS, seeds=SEED_MODELS),
        ))
        print(f"\nDone! Wrote Model-on-x grouped plots and tables to {out_root}")
        return
    if args.tables_only:
        summaries = {smp: json.load(open(os.path.join(out_root, "fhc", f"s{smp}", "summary.json")))
                     for smp in SAMPLES}
        write_comparison_tables(summaries, model_specs, out_root)
        s3 = summaries["3"]
        report.write_json(os.path.join(out_root, "provenance.json"), dict(
            script=os.path.abspath(__file__),
            code=data.code_version(),
            code_hashes=data.code_hashes(os.path.abspath(__file__), compare.__file__),
            command=shlex.join([sys.executable, "-I"] + sys.argv),
            created=datetime.datetime.now().isoformat(timespec="seconds"),
            test_fingerprint_sha256=s3["provenance"]["test_fingerprint_sha256"],
            models=[dict(label=m["label"], trial=m["trial"], scorecard=m["scorecard"],
                         scorecard_sha256=m["scorecard_sha256"]) for m in s3["provenance"]["models"]],
        ))
        print(f"\nDone! Wrote comparison tables and provenance to {out_root}")
        return
    if os.path.exists(out_root):
        sys.exit(f"Refusing to overwrite {out_root}")
    # Verify all required scorecards exist before doing any work
    missing = []
    for label, trial, sc_rel, _ in model_specs:
        p = os.path.join(RUNS_ROOT, trial, "fhc", sc_rel, "scorecard.json")
        if not os.path.exists(p):
            missing.append(f"{label}: {p}")
    if missing:
        sys.exit("Missing scorecards:\n  " + "\n  ".join(missing))

    compare.MODEL_SETS["r13-comparison"] = dict(
        reference="r08-50ep",
        models=[(lbl, tr, sc) for lbl, tr, sc, _ in model_specs],
    )
    models = compare.resolve_models("fhc", RUNS_ROOT, "r13-comparison")
    ref, id_scan = compare.load_all(models, "123")
    axes = ellipse_axes(ref["fp"])
    if axes["provisional"]:
        sys.exit("Ellipse axes are provisional; refusing to run")
    cuts = rg.CUT_SETS["v2"]
    rg.check_cuts(cuts)

    os.makedirs(out_root)
    summaries = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(run_sample, smp, models, ref, id_scan, axes, cuts, out_root): smp
                for smp in SAMPLES}
        for fut in as_completed(futs):
            smp, summary = fut.result()
            summaries[smp] = summary

    write_comparison_tables(summaries, model_specs, out_root)
    report.write_json(os.path.join(out_root, "provenance.json"), dict(
        script=os.path.abspath(__file__),
        code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__), compare.__file__),
        command=shlex.join([sys.executable, "-I"] + sys.argv),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        test_fingerprint_sha256=ref["fp"],
        models=[dict(label=m["label"], trial=m["trial"], scorecard=m["scorecard_path"],
                     scorecard_sha256=m["scorecard_sha256"]) for m in models],
    ))
    print(f"\nDone! Wrote comparison tables and figures to {out_root}")


if __name__ == "__main__":
    main()
