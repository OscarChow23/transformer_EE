#!/usr/bin/env python
"""Paired FHC regional comparison under post-hoc early stopping: Win W=7, min_delta=0.1% on weight_block.

Replays MVtrainer._should_early_stop with window=7, min_delta_pct=0.1% on every fixed-length run's
weight_block validation loss, reuses any existing scorecard whose epoch matches, infers + scorecards
any missing Win7 checkpoints into OUT_DIR/win7_picks/, then runs the paired v2 regional comparison
(500 bootstrap resamples, Asimov Z oscillation) and renders strictly Model-on-x vertical labeled
grouped/stacked bar plots (via compare.grouped & compare.contribution_block_figure) plus tables.

Usage:
    python -I pcnumu/studies/20261130_r13-win7-comparison/run_win7_comparison.py OUT_DIR
"""
import argparse
import csv
import datetime
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, os.path.join(REPO, "pcnumu/eval")]
from pcnumu.core import data, epochs, oscillation as osc, regional as rg, report, style  # noqa: E402
from pcnumu.core.metrics import ellipse_axes, inside_ellipse, relative_error  # noqa: E402
from pcnumu.eval import compare  # noqa: E402
import pick_epoch  # noqa: E402

RUNS_ROOT = compare.RUNS_ROOT
SAMPLES = ("3", "2", "23", "1")
N_BOOT = 500
SEED = 20261116
WIN_W = 7
MIN_DELTA_PCT = 0.1

# (short_name, trial_rel, is_fixed_length, seed_group, in_primary_plot)
SPECS = [
    ("r08", "r08_per-sample-flat", False, None, True),
    ("r08-50ep", "r11/r11_r08-50ep", True, None, True),
    ("cosFG-50ep seed1", "r10/r10_cos-flipgreen-50ep", True, "cosFG-50ep (Win7)", True),
    ("cosFG-50ep seed2", "r10/r10_cos-flipgreen-50ep-seed2", True, "cosFG-50ep (Win7)", False),
    ("cosFG-50ep seed3", "r10/r10_cos-flipgreen-50ep-seed3", True, "cosFG-50ep (Win7)", False),
    ("cosFG-50ep seed4", "r10/r10_cos-flipgreen-50ep-seed4", True, "cosFG-50ep (Win7)", False),
    ("B2n", "r11/r11_sampler-B2n", True, None, True),
    ("flat-ext", "r12/r12_flat-ext", True, None, True),
    ("s1none seed1", "r12/r12_flat-ext-s1none", True, "s1none (Win7)", True),
    ("s1none seed2", "r13/r13_s1none-seed2", True, "s1none (Win7)", True),
    ("s1none seed3", "r13/r13_s1none-seed3", True, "s1none (Win7)", True),
    ("s1none-P50-a0.5", "r13/r13_s1none-lin-P50-a0.5", True, None, True),
    ("P25-a0.5 seed1", "r12/r12_b2n-lin-P25-a0.5", True, "P25-a0.5 (Win7)", True),
    ("P25-a0.5 seed2", "r13/r13_b2n-lin-P25-a0.5-seed2", True, "P25-a0.5 (Win7)", True),
    ("P25-a0.5 seed3", "r13/r13_b2n-lin-P25-a0.5-seed3", True, "P25-a0.5 (Win7)", True),
]


def replay_win7(loss):
    return epochs.replay_early_stop(loss, window=WIN_W, min_delta_pct=MIN_DELTA_PCT)


def prepare_win7_models(out_root):
    """Resolve or infer+scorecard each model's Win7 checkpoint; return list of model dicts for compare.load_all."""
    picks_root = os.path.join(out_root, "win7_picks")
    os.makedirs(picks_root, exist_ok=True)
    resolved = []
    for short, trial_rel, fixed, grp, in_primary in SPECS:
        rd = os.path.join(RUNS_ROOT, trial_rel, "fhc")
        if not fixed:
            sc_path = os.path.join(rd, "scorecard", "scorecard.json")
            card = json.load(open(sc_path))
            ep = card["training"]["best_epoch"]
            label = f"{short} (ep{ep})"
            resolved.append(dict(
                label=label, short=short, trial=trial_rel, group=grp, in_primary=in_primary,
                stop_epoch=ep, pick_epoch=ep, scorecard_path=sc_path,
                scorecard_sha256=data.sha256_file(sc_path), scorecard=card,
                model_dir=card["model_dir"], reused=True,
            ))
            continue

        rows, ep_lines, done = epochs.parse_log(os.path.join(rd, "train.log"))
        (md,) = glob.glob(os.path.join(rd, "model_*"))
        cfg = json.load(open(os.path.join(md, "input.json")))
        n_ep = cfg["model"]["epochs"]
        assert done and len(rows) == n_ep, trial_rel
        wb = [r[2] for r in rows]
        stop_ep, pk_ep = replay_win7(wb)
        label = f"{short} (ep{pk_ep})"

        # Reuse existing pick scorecard if epoch matches
        existing_picks = json.load(open(os.path.join(rd, "picks", "picks.json")))["picks"]
        matched_rule = next((k for k, v in existing_picks.items() if v["epoch"] == pk_ep), None)
        if matched_rule:
            sc_path = os.path.join(existing_picks[matched_rule]["scorecard"], "scorecard.json")
            card = json.load(open(sc_path))
            print(f"[REUSE {matched_rule}] {label}", flush=True)
            resolved.append(dict(
                label=label, short=short, trial=trial_rel, group=grp, in_primary=in_primary,
                stop_epoch=stop_ep, pick_epoch=pk_ep, scorecard_path=sc_path,
                scorecard_sha256=data.sha256_file(sc_path), scorecard=card,
                model_dir=card["model_dir"], reused=True,
            ))
            continue

        # Infer on GPU and generate scorecard in OUT_DIR/win7_picks/<trial_name>/
        slug = os.path.basename(trial_rel)
        od = os.path.join(picks_root, slug)
        pdir = os.path.join(od, f"picked_win7_ep{pk_ep}")
        sdir = os.path.join(od, f"scorecard_win7_ep{pk_ep}")
        os.makedirs(pdir)
        ckpt = os.path.join(md, f"last_model_epoch_{pk_ep:04d}.zip")
        out_csv = os.path.join(pdir, "result.csv")
        print(f"[INFER] {label} (stop={stop_ep}) from {os.path.basename(ckpt)} ...", flush=True)
        pick_epoch.infer(cfg, {ckpt: out_csv})
        shutil.copyfile(os.path.join(md, "input.json"), os.path.join(pdir, "input.json"))
        os.symlink(ckpt, os.path.join(pdir, os.path.basename(ckpt)))
        meta = json.load(open(os.path.join(md, "checkpoint_metadata.json")))
        row = rows[pk_ep]
        pick_meta = dict(
            meta,
            best_model={"epoch": pk_ep, "validation_loss": row[1], "filename": os.path.basename(ckpt)},
            pick={"rule": "replay_win7", "objective": "weight_block_win7_0.1pct",
                  "objective_value": row[2], "replay_stop_epoch": stop_ep},
        )
        report.write_json(os.path.join(pdir, "checkpoint_metadata.json"), pick_meta)
        subprocess.run(
            [sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), rd,
             "--model-dir", pdir, "--out-dir", sdir],
            check=True,
        )
        sc_path = os.path.join(sdir, "scorecard.json")
        card = json.load(open(sc_path))
        resolved.append(dict(
            label=label, short=short, trial=trial_rel, group=grp, in_primary=in_primary,
            stop_epoch=stop_ep, pick_epoch=pk_ep, scorecard_path=sc_path,
            scorecard_sha256=data.sha256_file(sc_path), scorecard=card,
            model_dir=card["model_dir"], reused=False,
        ))
    return resolved


def subset_summary(summary, keep_labels):
    keep = [m for m in keep_labels if m in summary["results"]]
    ref = summary["reference_model"] if summary["reference_model"] in keep else keep[0]
    return dict(
        summary, models=keep, reference_model=ref,
        results={m: summary["results"][m] for m in keep},
        provenance=dict(summary["provenance"],
                        models=[m for m in summary["provenance"]["models"] if m["label"] in keep]),
    )


def render_model_on_x(summary, out):
    """Canonical vertical labeled grouped/stacked bar plots: Model on x-axis, metric on y-axis."""
    style.use()
    os.makedirs(out, exist_ok=True)
    c = summary["cuts"]
    sname = compare.sample_label(summary["sample"])
    for name, title, ylabel, metric, windows, count, zero in compare.plot_specs(c):
        ss = compare.series(summary, metric, windows, count)
        caption = (
            f"{title} for FHC {sname} test events under post-hoc early stopping (Win W=7, min_delta=0.1% on "
            f"weight_block; fingerprint {summary['provenance']['test_fingerprint_sha256'][:12]}). Models on "
            "x-axis, metric on y-axis, coloured per true-energy window with 2-decimal bar labels and 68% paired "
            f"bootstrap intervals ({summary['bootstrap']['n_boot']} resamples; finite test events only, not seed "
            "spread). Note: s1none seed1 (ep42) is identical to r13_s1none-100ep under Win W=7."
        )
        compare.grouped(summary, out, name, title, ylabel, ss, compare.limits([ss], zero), zero,
                        labeled=True, caption=caption)
    loaded = [(out, summary, None)]
    compare.contribution_block_figure(summary, out, compare.contribution_block_ylim(loaded))


def run_sample(sample, models, ref, id_scan, axes, cuts, out_root, primary_labels, seed_labels):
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
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise RuntimeError(f"Sample {sample} checks failed: {json.dumps(failed, indent=2, default=str)}")

    reps = rg.paired_bootstrap(
        t, events, N_BOOT, SEED, cuts, weights=weights,
        progress=lambda i: print(f"  s{sample} bootstrap {i}/{N_BOOT}", flush=True),
    )
    ref_label = next(m["label"] for m in models if m["short"] == "r08-50ep")
    results, paired = rg.summarise(point, reps, ref_label, cuts)

    summary = dict(
        schema=compare.REGIONAL_SCHEMA_V2,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        horn="fhc", sample=sample, model_set="r13-win7", reference_model=ref_label,
        models=[m["label"] for m in models],
        cuts=cuts, units="fractions (display x100 as percent)",
        bootstrap=dict(n_boot=N_BOOT, seed=SEED, interval="central 68% of defined replicates",
                       meaning="finite-event uncertainty conditional on Win7 checkpoints; not seed spread"),
        ellipse=dict(lookup=axes["frozen_as"], a_percent=a_pct, b_percent=b_pct, provisional=False),
        oscillation=dict(point=osc.ASIMOV_Z, antineutrino=False, matter=True),
        truth_population=dict(status="unverified", evidence=""),
        provenance=dict(
            code=data.code_version(),
            code_sha256=data.code_hashes(os.path.abspath(__file__), compare.__file__),
            test_fingerprint_sha256=ref["fp"], id_scan=id_scan,
            models=[dict(label=m["label"], short=m["short"], trial=m["trial"],
                         scorecard=m["scorecard_path"], scorecard_sha256=m["scorecard_sha256"],
                         model_dir=m["model_dir"], seed=m["cfg"].get("seed"),
                         stop_epoch=m["stop_epoch"], best_epoch=m["pick_epoch"],
                         pick_rule="best_model" if m["short"] == "r08" else "replay_win7")
                    for m in models],
        ),
        results=results, paired_diff_vs_reference=paired, checks=checks,
    )
    s_out = os.path.join(out_root, "fhc", f"s{sample}")
    os.makedirs(s_out, exist_ok=False)
    report.write_json(os.path.join(s_out, "summary.json"), summary, sidecar=True)
    report.write_json(os.path.join(s_out, "checks.json"), checks)

    render_model_on_x(subset_summary(summary, primary_labels), os.path.join(out_root, "primary", "fhc", f"s{sample}"))
    render_model_on_x(subset_summary(summary, seed_labels), os.path.join(out_root, "seeds", "fhc", f"s{sample}"))
    print(f"Finished FHC s{sample}", flush=True)
    return sample, summary


def fmt_val(ent, signed=False):
    v = 100.0 * ent["value"]
    se = 50.0 * (ent["hi68"] - ent["lo68"])
    return f"{v:+.2f} ± {se:.2f}" if signed else f"{v:.2f} ± {se:.2f}"


def write_tables(summaries, models, out_root):
    grp_by_lbl = {m["label"]: m["group"] for m in models}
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
        "# R13 Numerical Model-Comparison Table under Post-Hoc Early Stopping (`Win W=7, 0.1%`, FHC)",
        "",
        f"All models evaluated on the identical frozen FHC `training_v3` test set "
        f"(fingerprint `{summaries['3']['provenance']['test_fingerprint_sha256'][:12]}`). Units: **percent [%]**.",
        "",
        "- **Early-stopping rule:** `MVtrainer._should_early_stop` replayed on `weight_block` validation loss with "
        "**`window = 7`, `min_delta = 0.1%`** (`r08` kept at its original `W=5` ep 21 baseline). Note: `s1none seed1 (ep42)` "
        "is bitwise identical to `r13_s1none-100ep` under `Win W=7`.",
        "- **Per-model ±:** half 68% paired bootstrap interval (500 resamples; finite test events only). "
        "**Seed-summary ±:** empirical sample SD (`ddof=1`) across seeds.",
        f"- **Caveats:** All r08–r13 runs are FHC, no-noise. Sampler caveats apply to `B2n` and `P25-a0.5`. {compare.CAVEAT}",
        "",
    ]
    csv_rows = []
    for sample in SAMPLES:
        s = summaries[sample]
        meta = {m["label"]: m for m in s["provenance"]["models"]}
        md += [f"## {compare.sample_label(sample)}", "", "### Seed-aggregated summary (mean ± sample SD)", ""]
        groups = []
        for m in models:
            if m["group"] and m["group"] not in groups:
                groups.append(m["group"])
        hdr_s = ["Family", "N seeds", "Stop / Pick epochs"] + [c[0] for c in COLS]
        rows_s = []
        for grp in groups:
            members = [m for m in s["models"] if grp_by_lbl.get(m) == grp]
            if len(members) < 2:
                continue
            ep_str = ", ".join(f"{meta[m]['stop_epoch'] or '-'}/{meta[m]['best_epoch']}" for m in members)
            row = [grp, str(len(members)), ep_str]
            for _, key, signed in COLS:
                vals = np.array([100.0 * s["results"][m][key]["value"] for m in members])
                mu, sd = float(vals.mean()), float(vals.std(ddof=1))
                row.append(f"{mu:+.2f} ± {sd:.2f}" if signed else f"{mu:.2f} ± {sd:.2f}")
            rows_s.append(row)
        md += [report.table(hdr_s, rows_s), "", "### Per-model values (value ± 68% bootstrap half-width)", ""]
        hdr = ["Model", "Seed", "Stop ep", "Pick ep"] + [c[0] for c in COLS]
        rows = []
        for m in s["models"]:
            pm = meta[m]
            r = [m, str(pm["seed"]), str(pm["stop_epoch"]) if pm["stop_epoch"] is not None else "never",
                 str(pm["best_epoch"])]
            cr = dict(sample=sample, model=m, trial=pm["trial"], seed=pm["seed"],
                      stop_epoch=pm["stop_epoch"], pick_epoch=pm["best_epoch"])
            for _, key, signed in COLS:
                ent = s["results"][m][key]
                r.append(fmt_val(ent, signed=signed))
                cr[key] = round(100.0 * ent["value"], 4)
                cr[key + "_se68"] = round(50.0 * (ent["hi68"] - ent["lo68"]), 4)
            rows.append(r)
            csv_rows.append(cr)
        md += [report.table(hdr, rows), ""]

    with open(os.path.join(out_root, "model_comparison_table.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_root, "model_comparison_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    args = ap.parse_args()
    out_root = os.path.abspath(args.out_dir)
    if os.path.exists(out_root):
        sys.exit(f"Refusing to overwrite {out_root}")
    os.makedirs(out_root)

    models = prepare_win7_models(out_root)
    ref, id_scan = compare.load_all(models, "123")
    axes = ellipse_axes(ref["fp"])
    if axes["provisional"]:
        sys.exit("Provisional ellipse axes")
    cuts = rg.CUT_SETS["v2"]
    rg.check_cuts(cuts)

    primary_labels = [m["label"] for m in models if m["in_primary"]]
    seed_labels = [m["label"] for m in models if m["group"] is not None]

    summaries = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(run_sample, smp, models, ref, id_scan, axes, cuts, out_root,
                            primary_labels, seed_labels): smp for smp in SAMPLES}
        for fut in as_completed(futs):
            smp, summary = fut.result()
            summaries[smp] = summary

    write_tables(summaries, models, out_root)
    report.write_json(os.path.join(out_root, "provenance.json"), dict(
        script=os.path.abspath(__file__),
        code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__), compare.__file__, pick_epoch.__file__),
        command=shlex.join([sys.executable, "-I"] + sys.argv),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        early_stopping=dict(rule="sliding_window", window=WIN_W, min_delta_pct=MIN_DELTA_PCT,
                            objective="weight_block"),
        test_fingerprint_sha256=ref["fp"],
        models=[dict(label=m["label"], trial=m["trial"], stop_epoch=m["stop_epoch"],
                     pick_epoch=m["pick_epoch"], reused=m["reused"],
                     scorecard=m["scorecard_path"], scorecard_sha256=m["scorecard_sha256"]) for m in models],
    ))
    print(f"\nDone! Wrote Win7 comparison plots and tables to {out_root}")


if __name__ == "__main__":
    main()

