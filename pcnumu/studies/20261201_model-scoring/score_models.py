#!/usr/bin/env python
"""Auto-discover ALL finished FHC models on the training_v3 test set, compute exact
CUTS_V2 regional metrics for S3 and S23 at ONE pick rule for every model, extract overtraining
diagnostics from train.log, compute metric spreads / seed-std / Pareto frontier, and rank all models
via reference-scaled scoring vs r08 across 4 weight profiles, with uncertainties on S(m):

  - paired bootstrap over test events (same resampled events for every model), s_k held fixed;
  - pooled within-family training-seed std of S(m) (families = same config, different seed/repeat);
  - "tied with #1" when the gap to the top model is below 1 sigma (sigma combines the bootstrap
    std of the paired difference and sqrt(2) x the seed std).

Pick rule (--pick): raw (default) = first lowest checkpoint loss = best_model.zip. For runs without a
picks/ folder this is their default scorecard (same rule). smoothed / replay_r08 exist only for runs
that went through pick_epoch.py; runs without them are excluded and listed.

Usage:
    CUDA_VISIBLE_DEVICES= python -I pcnumu/studies/20261201_model-scoring/score_models.py \
        --out-dir /data/nova/chow/pcnumu-analysis/studies/20261201_model-scoring_all-raw
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import re
import shlex
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, os.path.join(REPO, "pcnumu/eval")]
from pcnumu.core import data, oscillation as osc, regional as rg, report  # noqa: E402
from pcnumu.core.metrics import ellipse_axes, inside_ellipse, relative_error  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
PICK_RULES = ("raw", "smoothed", "replay_r08")

EPOCH_RE = re.compile(r"^Epoch:\s*(\d+),\s*train_loss:\s*(\S+),\s*valid_loss:\s*(\S+)\s*$")
VALID_FULL_RE = re.compile(
    r"^Epoch:\s*(\d+),\s*valid_full:\s*checkpoint=(\S+)\s+weight_block=(\S+)\s+unweighted=(\S+)\s*$"
)
ROUND_PREFIX_RE = re.compile(r"^r\d+[a-z]?_")
SEED_SUFFIX_RE = re.compile(r"^(.*?)(?:[-_]seed\d+)$")
# Configs whose seed-1 run carries a different name from its later seeds/repeats
FAMILY_ALIASES = {
    "flat-ext-s1none": "s1none",             # r12_flat-ext-s1none = s1none seed1 (r13_s1none-seed2/3)
    "s1-subsample-repeat": "s1-subsample",   # r07b/c/d = repeats of r07_s1-subsample
}

BIAS_WINDOWS = ("1-1.5", "1.5-2.5", "2.5-3", "3-6")
DIP_BINS = ("1.2-1.4", "1.4-1.6", "1.6-1.8", "1.8-2", "2-2.2", "2.2-2.4")
N_BOOT = 300
BOOT_SEED = 20261201


def discover_fhc_runs(pick_rule, runs_root=RUNS_ROOT):
    """Find all finished FHC model runs under runs_root (skipping smoke/debug runs), at one pick rule."""
    fhc_dirs = set()
    for pat in ("*/fhc", "*/*/fhc"):
        for d in glob.glob(os.path.join(runs_root, pat)):
            if os.path.isdir(d):
                fhc_dirs.add(os.path.abspath(d))

    found, skipped = [], []
    for fhc_dir in sorted(fhc_dirs):
        run_dir = os.path.dirname(fhc_dir)
        run_name = os.path.basename(run_dir)
        rel_trial = os.path.relpath(run_dir, runs_root)
        if any(tok in rel_trial.lower() for tok in ("smoke", "debug", "tmp", "test_only", "dryrun")):
            skipped.append((rel_trial, "smoke/debug name"))
            continue

        picked = os.path.join(fhc_dir, "picks", f"scorecard_{pick_rule}", "scorecard.json")
        default = os.path.join(fhc_dir, "scorecard", "scorecard.json")
        if os.path.exists(picked):
            sc_path, src = picked, f"picks/{pick_rule}"
        elif pick_rule == "raw" and os.path.exists(default):
            sc_path, src = default, "scorecard (best_model = raw)"
        else:
            skipped.append((rel_trial, f"no {pick_rule} scorecard"))
            continue

        try:
            card = json.load(open(sc_path))
            model_dir = card["model_dir"]
            meta = json.load(open(os.path.join(model_dir, "checkpoint_metadata.json")))
        except Exception as exc:
            skipped.append((rel_trial, f"bad scorecard/metadata: {exc}"))
            continue
        if not os.path.exists(os.path.join(model_dir, "result.csv")):
            skipped.append((rel_trial, f"missing result.csv in {model_dir}"))
            continue
        picked_ep = (meta.get("best_model") or {}).get("epoch")
        if picked_ep is None:
            skipped.append((rel_trial, "no best_model epoch in checkpoint_metadata.json"))
            continue

        train_log = os.path.join(fhc_dir, "train.log")
        found.append(dict(
            run_name=run_name,
            trial=rel_trial,
            pick_tag=f"{pick_rule} ep{int(picked_ep)}",
            picked_ep=int(picked_ep),
            scorecard_path=sc_path,
            scorecard_src=src,
            scorecard_sha256=data.sha256_file(sc_path),
            model_dir=model_dir,
            train_log=train_log if os.path.exists(train_log) else None,
            fp=card.get("test_set", {}).get("fingerprint_sha256", ""),
        ))
    names = [r["run_name"] for r in found]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        sys.exit(f"Duplicate run names in different trials: {sorted(dup)}")
    return found, skipped


def parse_train_log(log_path):
    """Parse the last training session in train.log."""
    ep_loss, vf_loss = {}, {}
    if not log_path or not os.path.exists(log_path):
        return ep_loss, vf_loss
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("Start Time:"):
                ep_loss, vf_loss = {}, {}
            elif (m := EPOCH_RE.match(line)):
                ep_loss[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            elif (m := VALID_FULL_RE.match(line)):
                vf_loss[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return ep_loss, vf_loss


def overtraining_stats(picked_ep, log_path):
    """Extract overtraining diagnostics from train.log (in %)."""
    ep_loss, vf_loss = parse_train_log(log_path)
    out = dict(picked_ep=picked_ep, n_epochs=len(ep_loss),
               rel_gap_pct=math.nan, val_drift_pct=math.nan, unw_drift_pct=math.nan)
    if ep_loss:
        vals = [v[1] for _, v in sorted(ep_loss.items())]
        min_v, last_v = min(vals), vals[-1]
        if min_v > 0:
            out["val_drift_pct"] = 100.0 * (last_v - min_v) / min_v
        if picked_ep in ep_loss:
            tr, va = ep_loss[picked_ep]
            if tr > 0:
                out["rel_gap_pct"] = 100.0 * (va - tr) / tr
    if vf_loss:
        unws = [v[2] for _, v in sorted(vf_loss.items())]
        min_u, last_u = min(unws), unws[-1]
        if min_u > 0:
            out["unw_drift_pct"] = 100.0 * (last_u - min_u) / min_u
    return out


def load_all_predictions(runs, ref_run_name):
    """Load aligned test predictions for all runs matching the reference test-set fingerprint."""
    ref_candidates = [r for r in runs if r["run_name"] == ref_run_name]
    if not ref_candidates:
        sys.exit(f"Reference run {ref_run_name!r} not found among discovered runs")
    ref_fp = ref_candidates[0]["fp"]

    kept, dropped_fp = [], []
    ref_data = None
    for r in runs:
        if r["fp"] != ref_fp:
            dropped_fp.append((r["trial"], f"different test fingerprint {r['fp'][:10]}"))
            continue
        cfg = json.load(open(os.path.join(r["model_dir"], "input.json")))
        smp, true, pred, fp = data.load_test_predictions(cfg, r["model_dir"])
        if fp != ref_fp:
            dropped_fp.append((r["trial"], f"recomputed fp mismatch {fp[:10]}"))
            continue
        if ref_data is None:
            ref_data = dict(smp=smp, true=true, fp=fp)
        r["pred"] = pred
        r["ot"] = overtraining_stats(r["picked_ep"], r["train_log"])
        kept.append(r)
        print(f"  loaded {r['run_name']} ({r['pick_tag']})", flush=True)
    return ref_data, kept, dropped_fp


def derived_metrics(pm):
    """The scoring metrics (in %) from one model_metrics dict. Works on scalars or bootstrap arrays."""
    biases = {w: 100.0 * np.asarray(pm[f"bias|{w}"], float) for w in BIAS_WINDOWS}
    pull_signed = biases["1-1.5"] - biases["3-6"]
    pull_abs = np.abs(pull_signed)
    bias_rms = np.sqrt(sum(b * b for b in biases.values()) / len(biases))
    ell_13 = 100.0 * np.asarray(pm["ellipse_fraction|1-3"], float)
    ell_36 = 100.0 * np.asarray(pm["ellipse_fraction|3-6"], float)
    # Total >= 4 GeV oscillated contamination in each dip reco bin (sum 4-6 and 6-inf)
    dip = [100.0 * (np.asarray(pm[f"contam|osc|4-6|{bk}"], float) + np.asarray(pm[f"contam|osc|6-inf|{bk}"], float))
           for bk in DIP_BINS if f"contam|osc|4-6|{bk}" in pm and f"contam|osc|6-inf|{bk}" in pm]
    out = dict(
        res_13=100.0 * np.asarray(pm["resolution|1-3"], float),
        res_36=100.0 * np.asarray(pm["resolution|3-6"], float),
        ell_13=ell_13,
        ell_36=ell_36,
        ell_def=0.7 * (100.0 - ell_13) + 0.3 * (100.0 - ell_36),
        mig_13=100.0 * np.asarray(pm["window|osc|4-inf|1-3"], float),
        mig_maxbin=np.nanmax(np.stack(dip), axis=0) if dip else np.nan,
        b_1_15=biases["1-1.5"],
        b_15_25=biases["1.5-2.5"],
        b_25_3=biases["2.5-3"],
        b_3_6=biases["3-6"],
        pull_signed=pull_signed,
        pull_abs=pull_abs,
        bias_rms=bias_rms,
        bias_combo=0.5 * pull_abs + 0.5 * bias_rms,
    )
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def compute_sample(ref_data, runs, sample, n_boot):
    """Nominal metric rows and paired-bootstrap replicates of the scoring metrics for one sample."""
    sel = np.isin(ref_data["smp"], list(sample))
    t = ref_data["true"]["trueE"][sel]
    tmu = ref_data["true"]["trueLepE"][sel]
    axes = ellipse_axes(ref_data["fp"])
    if axes.get("provisional"):
        sys.exit("Provisional ellipse axes")
    a_pct, b_pct = axes["a_percent"], axes["b_percent"]
    w_osc = osc.p_mumu(t, osc.ASIMOV_Z, antineutrino=False, matter=True)
    weights = dict(unosc=np.ones(t.size), osc=w_osc)

    rows, events = [], {}
    for run in runs:
        p = run["pred"]["trueE"][sel]
        r_nu = relative_error(p, t)
        r_mu = relative_error(run["pred"]["trueLepE"][sel], tmu)
        ins = inside_ellipse(100.0 * r_nu, 100.0 * r_mu, a_pct, b_pct)
        events[run["run_name"]] = dict(r=r_nu, inside=ins, p=p)
        pm = rg.model_metrics(t, r_nu, ins, p, rg.CUTS_V2, weights)
        rows.append(dict(model=run["run_name"], pick=run["pick_tag"], trial=run["trial"],
                         family=seed_family(run["run_name"]), n_events=int(t.size),
                         **derived_metrics(pm), **run["ot"]))

    print(f"  S{sample}: paired bootstrap, {n_boot} resamples x {len(runs)} models ...", flush=True)
    reps = rg.paired_bootstrap(t, events, n_boot, BOOT_SEED, rg.CUTS_V2,
                               progress=lambda i: print(f"    S{sample} rep {i}", flush=True),
                               weights=dict(osc=w_osc))  # only osc-weighted keys are used
    boot = {m: derived_metrics(rep) for m, rep in reps.items()}
    return rows, boot


def seed_family(run_name):
    """Config family: drop the round prefix (rNN_, rNNb_) and a trailing -seedN, then apply aliases."""
    base = ROUND_PREFIX_RE.sub("", run_name)
    m = SEED_SUFFIX_RE.match(base)
    base = m.group(1) if m else base
    return FAMILY_ALIASES.get(base, base)


def pooled_within_std(values_by_model, rows):
    """Pooled within-family std of a per-model value (families with >= 2 members)."""
    groups = defaultdict(list)
    for r in rows:
        v = values_by_model[r["model"]]
        if not math.isnan(v):
            groups[r["family"]].append(v)
    ss, df = 0.0, 0
    for vals in groups.values():
        if len(vals) >= 2:
            mu = sum(vals) / len(vals)
            ss += sum((x - mu) ** 2 for x in vals)
            df += len(vals) - 1
    return (math.sqrt(ss / df) if df > 0 else math.nan), df


def compute_spreads(rows, metric_specs):
    """Compute IQR, std, and pooled within-family seed std across all models."""
    spreads = {}
    for key, _ in metric_specs:
        vals = np.array([r[key] for r in rows if not math.isnan(r[key])], dtype=float)
        q25, q75 = np.percentile(vals, [25, 75])
        iqr = float(q75 - q25)
        std = float(np.std(vals, ddof=1)) if vals.size > 1 else math.nan
        seed_std, _ = pooled_within_std({r["model"]: r[key] for r in rows}, rows)
        noise_floor = max(2.0 * seed_std if not math.isnan(seed_std) else 0.0, 1e-6)
        s_k = max(iqr, noise_floor)
        spreads[key] = dict(min=float(vals.min()), max=float(vals.max()), iqr=iqr, std=std,
                            seed_std=seed_std, s_k=s_k)
    return spreads


def pareto_front(rows, keys):
    front = set()
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if all(b[k] <= a[k] for k in keys) and any(b[k] < a[k] for k in keys):
                dominated = True
                break
        if not dominated:
            front.add(a["model"])
    return front


def score(metrics, ref_metrics, spreads, weights):
    """S(m) = sum_k w_k (x_k - x_k(ref)) / s_k with normalised weights (scalars or bootstrap arrays)."""
    wsum = sum(weights.values())
    return sum((w / wsum) * (metrics[k] - ref_metrics[k]) / spreads[k]["s_k"] for k, w in weights.items())


def rank_profiles(rows, boot, ref_name, spreads, profiles):
    """Per profile: rank, S, bootstrap std of S, seed std of S, gap to #1 with its sigma, tie tier."""
    ref_row = next(r for r in rows if r["model"] == ref_name)
    results = {}
    for pname, weights in profiles.items():
        S = {r["model"]: float(score(r, ref_row, spreads, weights)) for r in rows}
        S_boot = {m: score(boot[m], boot[ref_name], spreads, weights) for m in S}
        seed_std, seed_df = pooled_within_std(S, rows)
        order = sorted(S, key=S.get)
        top = order[0]
        res = {}
        for rank, m in enumerate(order, 1):
            d_boot = S_boot[m] - S_boot[top]
            boot_diff_std = float(np.nanstd(d_boot, ddof=1))
            sig = math.sqrt(boot_diff_std ** 2 + 2.0 * (seed_std if not math.isnan(seed_std) else 0.0) ** 2)
            gap = S[m] - S[top]
            z = gap / sig if sig > 0 else (0.0 if gap == 0 else math.inf)
            res[m] = dict(rank=rank, S=S[m], boot_std=float(np.nanstd(S_boot[m], ddof=1)),
                          gap=gap, gap_sig=sig, z=z, tier="≈#1" if z < 1 else ("~#1" if z < 2 else ""))
        results[pname] = dict(models=res, seed_std=seed_std, seed_df=seed_df, top=top)
    return results


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def fmt(x, d=2):
    return "—" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=RUNS_ROOT)
    ap.add_argument("--pick", default="raw", choices=PICK_RULES, help="One pick rule for every model")
    ap.add_argument("--ref", default="r08_per-sample-flat", help="Reference model run_name for S(m)=0")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(out_dir):
        sys.exit(f"Refusing to overwrite {out_dir}")

    runs, skipped = discover_fhc_runs(args.pick, args.runs_root)
    print(f"Discovered {len(runs)} FHC runs at pick={args.pick} ({len(skipped)} skipped)", flush=True)
    ref_data, kept, dropped_fp = load_all_predictions(runs, args.ref)
    print(f"Loaded {len(kept)} runs sharing test fingerprint {ref_data['fp'][:12]}", flush=True)

    metric_specs = [
        ("res_13", "Res [1,3) [%]"),
        ("res_36", "Res [3,6) [%]"),
        ("ell_def", "Ellipse deficit 70/30 [%]"),
        ("mig_13", "Osc Mig [4,inf)->[1,3) [%]"),
        ("bias_combo", "Bias/Pull combo [%]"),
    ]
    profiles = {
        "Equal (5-way)": dict(res_13=1, res_36=1, ell_def=1, mig_13=1, bias_combo=1),
        "Balanced (User)": dict(res_13=30, mig_13=25, bias_combo=20, ell_def=15, res_36=10),
        "Dip-Clean / Mig": dict(mig_13=40, bias_combo=25, res_13=20, ell_def=10, res_36=5),
        "Res / Ellipse": dict(res_13=40, ell_def=25, res_36=15, mig_13=10, bias_combo=10),
    }
    pnames = list(profiles)
    bname = "Balanced (User)"

    families = defaultdict(list)
    for r in kept:
        families[seed_family(r["run_name"])].append(r["run_name"])
    multi = {f: ms for f, ms in sorted(families.items()) if len(ms) >= 2}

    md = [
        f"# Full FHC Model Scoring & Ranking Report ({len(kept)} models, pick = `{args.pick}` for all)",
        "",
        f"- **Pick rule:** `{args.pick}` for every model"
        + (" (first lowest checkpoint loss = `best_model.zip`; for runs without `picks/` this is their default "
           "scorecard, which is the same checkpoint)." if args.pick == "raw" else "."),
        f"- **Reference model ($S(m) = 0$):** `{args.ref}`",
        f"- **Test-set fingerprint:** `{ref_data['fp'][:12]}` (identical events across all {len(kept)} models)",
        f"- **Score convention:** $S(m) = \\sum_k w_k (x_k(m) - x_k(\\text{{ref}})) / s_k$; **lower (more negative) = better**.",
        f"- **Uncertainties:** σ_boot = std of S(m) over {args.n_boot} paired bootstrap resamples of test events "
        f"(same events for all models, $s_k$ fixed; seed {BOOT_SEED}). σ_seed = pooled within-family std of S(m) "
        "over training seeds/repeats (families below). Gap to #1 has σ = √(σ_boot(S_m − S_#1)² + 2 σ_seed²); "
        "**≈#1** = gap < 1σ, **~#1** = gap < 2σ. Models with one seed get the pooled σ_seed.",
        "- **Seed families used for σ_seed and seed std:** "
        + "; ".join(f"`{f}`: " + ", ".join(ms) for f, ms in multi.items()),
        "",
    ]

    all_rows, all_ranks = {}, {}
    for sample in ("3", "23"):
        rows, boot = compute_sample(ref_data, kept, sample, args.n_boot)
        all_rows[sample] = rows
        spreads = compute_spreads(rows, metric_specs)
        pareto_4 = pareto_front(rows, ["res_13", "mig_13", "bias_combo", "ell_def"])
        pareto_5 = pareto_front(rows, ["res_13", "res_36", "mig_13", "bias_combo", "ell_def"])
        ranks = rank_profiles(rows, boot, args.ref, spreads, profiles)
        all_ranks[sample] = ranks
        for r in rows:
            for p in pnames:
                rm = ranks[p]["models"][r["model"]]
                r[f"S|{p}"], r[f"S_boot_std|{p}"], r[f"rank|{p}"] = rm["S"], rm["boot_std"], rm["rank"]

        md += [f"## Sample S{sample} (N = {rows[0]['n_events']} test events)", ""]
        md += ["### 1. Raw Metrics (%)", ""]
        hdr = ["Model", "Pick", "Res [1,3)", "Res [3,6)", "Ell [1,3)", "Ell [3,6)", "Osc Mig [1,3)",
               "Max Dip Bin", "Pull (b1-b4)", "Bias RMS", "Bias Combo", "Val-Tr Gap", "Val Drift",
               "Unw Drift", "Pareto"]
        trows = []
        for r in rows:
            pflag = "★ (4D)" if r["model"] in pareto_4 else ("☆ (5D)" if r["model"] in pareto_5 else "")
            trows.append([
                r["model"], r["pick"], fmt(r["res_13"]), fmt(r["res_36"]), fmt(r["ell_13"]), fmt(r["ell_36"]),
                fmt(r["mig_13"]), fmt(r["mig_maxbin"]), fmt(r["pull_signed"]), fmt(r["bias_rms"]),
                fmt(r["bias_combo"]), fmt(r["rel_gap_pct"], 1), fmt(r["val_drift_pct"], 1),
                fmt(r["unw_drift_pct"], 1), pflag,
            ])
        md += [md_table(hdr, trows), ""]

        md += ["### 2. Metric Spreads & Reference Scales ($s_k$)", ""]
        shdr = ["Metric", "Min", "Max", "IQR", "Std", "Seed Std", "Suggested $s_k$"]
        srows = [[label, fmt(spreads[k]["min"]), fmt(spreads[k]["max"]), fmt(spreads[k]["iqr"]),
                  fmt(spreads[k]["std"]), fmt(spreads[k]["seed_std"], 3), fmt(spreads[k]["s_k"], 3)]
                 for k, label in metric_specs]
        md += [md_table(shdr, srows), ""]

        md += [f"### 3. Reference-Scaled Rankings vs `{args.ref}` (lower $S(m)$ = better)", "",
               "Cells: rank (S(m) ± σ_boot) and tie tier vs that profile's #1. σ_seed of S(m) per profile: "
               + ", ".join(f"{p} {fmt(ranks[p]['seed_std'])} (df {ranks[p]['seed_df']})" for p in pnames) + ".",
               ""]
        rhdr = ["Model", "Pick"] + pnames + ["Mean Rank", "Pareto"]
        ordered = sorted(rows, key=lambda r: sum(ranks[p]["models"][r["model"]]["rank"] for p in pnames))
        rrows = []
        for r in ordered:
            m = r["model"]
            cells = []
            for p in pnames:
                e = ranks[p]["models"][m]
                cells.append(f"#{e['rank']} ({e['S']:+.2f} ± {e['boot_std']:.2f}) {e['tier']}".rstrip())
            mr = sum(ranks[p]["models"][m]["rank"] for p in pnames) / len(pnames)
            pflag = "★" if m in pareto_4 else ("☆" if m in pareto_5 else "")
            rrows.append([m, r["pick"]] + cells + [f"{mr:.2f}", pflag])
        md += [md_table(rhdr, rrows), ""]

        bp = ranks[bname]
        md += [f"### 4. Gap to #1, {bname} profile (#1 = `{bp['top']}`)", "",
               f"σ_seed(S) = {fmt(bp['seed_std'])} (pooled, df {bp['seed_df']}). z = gap / σ.", ""]
        ghdr = ["Rank", "Model", "Family", "S(m)", "σ_boot", "Gap to #1", "σ(gap)", "z", "Tier"]
        grows = []
        for m, e in sorted(bp["models"].items(), key=lambda kv: kv[1]["rank"]):
            grows.append([f"#{e['rank']}", m, seed_family(m), f"{e['S']:+.2f}", fmt(e["boot_std"]),
                          f"{e['gap']:+.2f}", fmt(e["gap_sig"]), fmt(e["z"], 1), e["tier"]])
        md += [md_table(ghdr, grows), ""]

        fam_rows = []
        for f, ms in multi.items():
            vals = [bp["models"][m]["S"] for m in ms]
            fam_rows.append([f, len(ms), f"{np.mean(vals):+.2f}", fmt(float(np.std(vals, ddof=1))),
                             ", ".join(f"{bp['models'][m]['S']:+.2f}" for m in ms)])
        md += [f"Seed families, {bname} S(m):", "",
               md_table(["Family", "N", "Mean S", "Std S", "Members' S"], fam_rows), ""]

    md += ["## S3 vs S23 Rank Stability (Balanced Profile)", "",
           "Note: S23 = S2 ∪ S3, so it contains every S3 event; this is not an independent check.", ""]
    chdr = ["Model", "S3 Rank (S(m))", "S23 Rank (S(m))", "ΔRank (S23 − S3)"]
    ordered = sorted(all_rows["3"], key=lambda r: all_ranks["3"][bname]["models"][r["model"]]["rank"])
    crows = []
    for r in ordered:
        m = r["model"]
        e3, e23 = all_ranks["3"][bname]["models"][m], all_ranks["23"][bname]["models"][m]
        crows.append([m, f"#{e3['rank']} ({e3['S']:+.2f})", f"#{e23['rank']} ({e23['S']:+.2f})",
                      f"{e23['rank'] - e3['rank']:+d}"])
    md += [md_table(chdr, crows), ""]

    if skipped or dropped_fp:
        md += ["## Excluded Runs (for transparency)", ""]
        md += [f"- `{tname}`: {reason}" for tname, reason in skipped + dropped_fp]
        md.append("")

    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "scoring_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    for sample, rows in all_rows.items():
        with open(os.path.join(out_dir, f"raw_metrics_s{sample}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    report.write_json(os.path.join(out_dir, "provenance.json"), dict(
        script=os.path.abspath(__file__),
        code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__)),
        command=shlex.join([sys.executable, "-I"] + sys.argv),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        pick_rule=args.pick,
        reference=args.ref,
        bootstrap=dict(n_boot=args.n_boot, seed=BOOT_SEED, resampled="test events, paired across models",
                       s_k="held fixed at nominal"),
        profiles=profiles,
        families=dict(families),
        test_fingerprint_sha256=ref_data["fp"],
        models=[dict(run_name=r["run_name"], trial=r["trial"], pick=r["pick_tag"], source=r["scorecard_src"],
                     scorecard=r["scorecard_path"], scorecard_sha256=r["scorecard_sha256"],
                     model_dir=r["model_dir"]) for r in kept],
        excluded=[dict(trial=t, reason=why) for t, why in skipped + dropped_fp],
    ))
    print(f"Wrote full scoring report ({len(kept)} models) to {out_dir}")


if __name__ == "__main__":
    main()
