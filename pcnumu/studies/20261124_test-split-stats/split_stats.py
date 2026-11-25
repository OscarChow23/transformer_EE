"""Test-set statistics of the training_v3 hash split, and what smaller nested test holdouts would give.

    python -I pcnumu/studies/20261124_test-split-stats/split_stats.py \
        --out /data/nova/chow/pcnumu-analysis/studies/20261124_test-split-stats [--boot 200]

Question (Linda, 24 Nov meeting): how many events are in the held-out test set by sample and true energy, what
per-bin statistical precision does that give around the oscillation peak, and how much test holdout is needed?
Read-only: no split file, config or run folder is written.

Split: every row has u = event_uniform(run, subrun, cycle, evt, seed 20261029) in [0, 1); test u < 0.20,
valid 0.20 <= u < 0.24, train otherwise (make_split_csv.py). The script recomputes u and stops unless it reproduces
the stored split column on every row. A candidate test fraction f keeps the test rows with u < f, so it is a nested
subset of the current test set; counts for f are exact, not scaled.

Counts are unweighted and unoscillated rows of the derived split CSV (one row per slice; subevt kept). Energy is
true trueE (GeV), bins lower-inclusive / upper-exclusive.

Precision per bin, for each sample and test fraction:
  rel_err             1/sqrt(N)
  bias_se / res_se    sigma/sqrt(N) and sigma/sqrt(2N), sigma = nominal (S1 and all 10%, S2 and S3 15%) and the
                      empirical r08_per-sample-flat trueE resolution in that bin and sample on the full 20% test set
                      (Gaussian approximations; the median's own SE is 1.25 sigma/sqrt(N))
  ellipse_se          sqrt(p(1-p)/N) at p = 0.65 and at r08's own ellipse fraction in that bin
Regional windows (1-3, 3-6 GeV, as pcnumu/core/regional.py) also get bootstrap SEs of the actual metrics (r08 trueE
bias/resolution, trueLepE resolution, ellipse fraction, frozen 22% circle) on the actual nested subset, and the
paired-bootstrap SE of the difference r08 - r07_s1-subsample on the same events (the quantity that matters when two
models are compared on one test set). These are compared with the r07 run-to-run sd (20261120_noise-floor-1to3).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import (ID_COLUMNS, code_hashes, code_version, load_test_predictions,  # noqa: E402
                              scorecard_of, sha256_file)
from pcnumu.core.metrics import PEAK_EDGES, ellipse_axes, inside_ellipse, relative_error, stats  # noqa: E402
from pcnumu.core.regional import CUTS_V2  # noqa: E402
from transformer_ee.utils.event_hash import event_uniform  # noqa: E402

DATA = "/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived"
CSV = DATA + "/dataset_transformer_ee_fd_{h}_nonswap_training_v3_split_v3features.csv"
MANIFEST = DATA + "/dataset_transformer_ee_fd_{h}_nonswap_training_v3_split_v3features.manifest.json"
RUNS = "/data/nova/chow/pcnumu-runs"
MODEL_A, MODEL_B = f"{RUNS}/r08_per-sample-flat", f"{RUNS}/r07_s1-subsample"
FLOOR = "/data/nova/chow/pcnumu-analysis/studies/20261120_noise-floor-1to3/summary.json"
SEED, F_TEST, F_VALID = 20261029, 0.20, 0.04
FRACTIONS = [0.20, 0.15, 0.10, 0.05]
TARGETS_N = [50_000, 70_000, 100_000]
SAMPLES = ["1", "2", "3", "all"]
SIGMA_NOM = {"1": 0.10, "2": 0.15, "3": 0.15, "all": 0.10}
P_ELL = 0.65
MIN_N_SIGMA = 50
INF = float("inf")
GRIDS = {
    "100MeV": np.round(np.arange(0.0, 5.0 + 1e-9, 0.1), 2),
    "200MeV": np.round(np.arange(0.0, 5.0 + 1e-9, 0.2), 2),
    "coarse": np.array([0.0, 1.0, 3.0, 6.0, 10.0, INF]),
    "v2_bias_windows": np.array([1.0, 1.5, 2.5, 3.0, 6.0]),
    "peak_pull_0p25": PEAK_EDGES,
}
WINDOWS = [(1.0, 3.0), (3.0, 6.0)]
assert [list(w) for w in WINDOWS] == CUTS_V2["resolution_windows"] == CUTS_V2["ellipse_windows"]


def smask(smp, k):
    return np.ones(smp.size, bool) if k == "all" else smp == k


def load_split(h):
    cols = ID_COLUMNS + ["sample", "trueE", "split"]
    df = pl.scan_csv(CSV.format(h=h), infer_schema_length=0).select(cols).collect()
    ids = {c: df[c].cast(pl.UInt64).to_numpy() for c in ID_COLUMNS[:4]}
    u = event_uniform(ids["run"], ids["subrun"], ids["cycle"], ids["evt"], SEED)
    split = df["split"].to_numpy().astype(str)
    expect = np.where(u < F_TEST, "test", np.where(u < F_TEST + F_VALID, "valid", "train"))
    bad = int(np.sum(expect != split))
    if bad:
        sys.exit(f"{h}: {bad} rows where the recomputed hash does not reproduce the split column")
    test = df.filter(pl.col("split") == "test")
    fp = hashlib.sha256(test.select(ID_COLUMNS + ["sample"]).write_csv().encode()).hexdigest()
    return dict(df=df, u=u, split=split, smp=df["sample"].to_numpy().astype(str),
                E=df["trueE"].cast(pl.Float64).to_numpy(), fp=fp)


def split_counts(h, d):
    rows = []
    df = d["df"]
    for sp in ["train", "valid", "test", "total"]:
        sel = df if sp == "total" else df.filter(pl.col("split") == sp)
        for k in SAMPLES:
            s = sel if k == "all" else sel.filter(pl.col("sample") == k)
            rows.append(dict(horn=h, split=sp, sample=k, rows=s.height, unique_slices=s.select(ID_COLUMNS).n_unique(),
                             unique_events=s.select(ID_COLUMNS[:4]).n_unique()))
    return rows


def model(run, h, fp_expect):
    sc = scorecard_of(os.path.join(run, h))
    mdir = sc["model_dir"]
    cfg = json.load(open(os.path.join(mdir, "input.json")))
    smp, true, pred, fp = load_test_predictions(cfg, mdir)
    if fp != sc["test_set"]["fingerprint_sha256"] or fp != fp_expect:
        sys.exit(f"{run}/{h}: test-set fingerprint differs from its scorecard or from the split file's test rows")
    ax = ellipse_axes(fp)
    rnu = relative_error(pred["trueE"], true["trueE"])
    rmu = relative_error(pred["trueLepE"], true["trueLepE"])
    return dict(run=os.path.basename(run), model_dir=mdir, smp=smp, E=true["trueE"], rnu=rnu, rmu=rmu,
                inside=inside_ellipse(100 * rnu, 100 * rmu, ax["a_percent"], ax["b_percent"]), axes=ax,
                scorecard=os.path.join(run, h, "scorecard", "scorecard.json"))


def metric_vec(m, idx):
    s_nu, s_mu = stats(m["rnu"][idx]), stats(m["rmu"][idx])
    return np.array([100 * s_nu["res"], 100 * s_nu["bias"], 100 * s_mu["res"], 100 * m["inside"][idx].mean()])


METRICS = ["trueE res", "trueE bias", "trueLepE res", "ellipse"]


def bootstrap(A, B, idx, n_boot, rng):
    """SD over resamples of model A's metrics and of the paired difference A - B (same resampled events)."""
    reps_a, reps_d = [], []
    for _ in range(n_boot):
        j = idx[rng.integers(0, idx.size, idx.size)]
        a = metric_vec(A, j)
        reps_a.append(a)
        reps_d.append(a - metric_vec(B, j))
    return np.std(reps_a, axis=0, ddof=1), np.std(reps_d, axis=0, ddof=1)


def binned_rows(h, grid, edges, uT, smpT, ET, A):
    rows = []
    for k in SAMPLES:
        sm = smask(smpT, k)
        for lo, hi in zip(edges[:-1], edges[1:]):
            inbin = sm & (ET >= lo) & (ET < hi)
            r = A["rnu"][inbin]
            sig = stats(r)["res"] if r.size >= MIN_N_SIGMA else np.nan
            p = float(A["inside"][inbin].mean()) if r.size else np.nan
            for f in FRACTIONS:
                n = int(np.sum(inbin & (uT < f)))
                inv = 1 / np.sqrt(n) if n else np.nan
                rows.append(dict(
                    horn=h, grid=grid, lo=lo, hi=hi if np.isfinite(hi) else None, test_fraction=f, sample=k, N=n,
                    rel_err_pct=100 * inv,
                    sigma_nominal_pct=100 * SIGMA_NOM[k], sigma_r08_pct=100 * sig,
                    bias_se_nominal_pct=100 * SIGMA_NOM[k] * inv, res_se_nominal_pct=100 * SIGMA_NOM[k] * inv / np.sqrt(2),
                    bias_se_r08_pct=100 * sig * inv, res_se_r08_pct=100 * sig * inv / np.sqrt(2),
                    ellipse_p_r08_pct=100 * p,
                    ellipse_se_p065_pct=100 * np.sqrt(P_ELL * (1 - P_ELL)) * inv,
                    ellipse_se_r08_pct=100 * np.sqrt(p * (1 - p)) * inv))
    return rows


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else f"{v:,}"


def plot(binned, out):
    """Test counts and 1/sqrt(N) vs trueE (200 MeV bins), per horn, S1/S2/S3/all, 20% vs 10% vs 5%."""
    style.use()
    fr_ls = {0.20: "-", 0.10: "--", 0.05: ":"}
    for what, ycol, ylab, logy in [("counts", "N", "Test events per 200 MeV (raw counts)", True),
                                   ("relerr", "rel_err_pct", r"$1/\sqrt{N}$ per 200 MeV bin (%)", True)]:
        fig, axes = style.figure(2, 1, size=(6.2, 4.6), sharey=True)
        for ax, h in zip(axes, ["fhc", "rhc"]):
            for k in SAMPLES:
                for f, ls in fr_ls.items():
                    rr = [r for r in binned if r["horn"] == h and r["grid"] == "200MeV" and r["sample"] == k
                          and r["test_fraction"] == f]
                    x = np.array([0.5 * (r["lo"] + r["hi"]) for r in rr])
                    y = np.array([r[ycol] for r in rr], float)
                    kw = style.line(k)
                    kw.update(ls=ls, marker=None)
                    ax.plot(x, y, label=style.SAMPLE_STYLE[k]["label"] if f == 0.20 else None, **kw)
            ax.axvspan(1.0, 3.0, color="0.92", zorder=0)
            if logy:
                ax.set_yscale("log")
            ax.set_xlim(0.4, 5)
            ax.set_ylim(*((0.5, 1e6) if what == "counts" else (0.2, 1e3)))
            style.labels(ax, style.E_TRUE, ylab)
            style.tag(ax, f"{style.HORN[h]} · test set", loc="upper right")
        for f, ls in fr_ls.items():
            axes[1].plot([], [], color="0.3", ls=ls, label=f"test {int(round(100 * f))}%")
        fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=11,
                   bbox_to_anchor=(0.5, -0.13))
        cap = (f"{'Unweighted, unoscillated test-set event counts' if what == 'counts' else 'Poisson relative error 1/sqrt(N)'}"
               " per 200 MeV bin of true trueE (0.4-5 GeV; no events below 0.5 GeV), MiniProd 6.1 training_v3 split "
               "(hash seed 20261029), FHC (left) and RHC (right), by sample (colour), for the current 20% test holdout "
               "(solid) and its nested 10% (dashed) and 5% (dotted) subsets (test rows with hash u < f; exact counts, not "
               "scaled). Grey band: 1-3 GeV peak region. N counts rows of the derived split CSV (one row per event). "
               + ("Supports: S2 is the statistical bottleneck at every fraction. At 5% its 1-3 GeV bins hold ~20-1,200 "
                  "events (FHC) and ~20-900 (RHC); every bin's count scales with the fraction because the subsets are nested."
                  if what == "counts" else
                  "Supports: halving the test fraction multiplies each bin's 1/sqrt(N) by about sqrt(2). In 1-3 GeV the median "
                  "S2 200 MeV bin goes from 2.6% (FHC) / 2.8% (RHC) at 20% to 5.1% / 5.5% at 5%; S3 from 1.3% / 1.1% to 2.7% / "
                  "2.2%. Counting statistics only: no training-seed variation."))
        style.save(fig, out, f"test_{what}_vs_trueE_200MeV", caption=cap)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    os.makedirs(a.out)
    floor = json.load(open(FLOOR))
    rng = np.random.default_rng(20261124)
    counts, binned, summary, regional, targets, inputs = [], [], [], [], [], {}

    for h in ["fhc", "rhc"]:
        man = json.load(open(MANIFEST.format(h=h)))
        if man["seed"] != SEED or man["fractions"]["test"] != F_TEST or man["fractions"]["valid"] != F_VALID:
            sys.exit(f"{h}: manifest split recipe differs from the assumed one")
        print(f"[{h}] loading split file", flush=True)
        d = load_split(h)
        counts += split_counts(h, d)
        A, B = model(MODEL_A, h, d["fp"]), model(MODEL_B, h, d["fp"])
        isT = d["split"] == "test"
        uT, smpT, ET = d["u"][isT], d["smp"][isT], d["E"][isT]
        if not (np.array_equal(smpT, A["smp"]) and np.allclose(ET, A["E"], rtol=0, atol=0)):
            sys.exit(f"{h}: test rows of the split file and the model's aligned rows differ")
        inputs[h] = dict(csv=CSV.format(h=h), csv_sha256_manifest=list(man["outputs"].values())[0],
                         manifest=MANIFEST.format(h=h), manifest_sha256=sha256_file(MANIFEST.format(h=h)),
                         test_fingerprint=d["fp"], models={m["run"]: dict(model_dir=m["model_dir"],
                                                                          scorecard=m["scorecard"], ellipse=m["axes"])
                                                           for m in (A, B)})
        for grid, edges in GRIDS.items():
            binned += binned_rows(h, grid, edges, uT, smpT, ET, A)

        # test fractions that give 50k / 70k / 100k test rows (all samples), and what each sample then holds
        us = np.sort(d["u"])
        for n in TARGETS_N:
            f = float(us[n - 1]) + 1e-12
            targets.append(dict(horn=h, target_test_rows=n, test_fraction=f,
                                **{f"N_S{k}": int(np.sum((uT < f) & (smpT == k))) for k in "123"},
                                **{f"N_S{k}_1to3": int(np.sum((uT < f) & (smpT == k) & (ET >= 1) & (ET < 3))) for k in "123"}))

        train_now = {k: int(np.sum(smask(d["smp"], k) & (d["split"] == "train"))) for k in SAMPLES}
        for f in FRACTIONS:
            for k in SAMPLES:
                sm = smask(d["smp"], k)
                sT = smask(smpT, k)
                tr = int(np.sum(sm & (d["u"] >= f + F_VALID)))  # valid kept at 4% (either band); train = u outside test and valid
                tr0 = int(np.sum(sm & (d["u"] >= f)))  # zero validation (undecided): shown separately
                rec = dict(horn=h, test_fraction=f, sample=k, N_test=int(np.sum(sT & (uT < f))),
                           N_test_1to3=int(np.sum(sT & (uT < f) & (ET >= 1) & (ET < 3))),
                           N_test_3to6=int(np.sum(sT & (uT < f) & (ET >= 3) & (ET < 6))),
                           N_train_valid4=tr, extra_train_pct_valid4=100 * (tr / train_now[k] - 1),
                           N_train_valid0=tr0, extra_train_pct_valid0=100 * (tr0 / train_now[k] - 1))
                for grid in ("100MeV", "200MeV"):
                    rr = [r["rel_err_pct"] for r in binned if r["horn"] == h and r["grid"] == grid and r["sample"] == k
                          and r["test_fraction"] == f and r["lo"] >= 1.0 - 1e-9 and r["hi"] <= 3.0 + 1e-9]
                    rec[f"worst_relerr_1to3_{grid}_pct"] = float(np.max(rr))
                    rec[f"median_relerr_1to3_{grid}_pct"] = float(np.median(rr))
                    rec[f"min_N_1to3_{grid}"] = int(round(1e4 / np.max(rr) ** 2))
                summary.append(rec)

        print(f"[{h}] regional bootstrap ({a.boot} resamples)", flush=True)
        for k in SAMPLES:
            sk = "Sall" if k == "all" else f"S{k}"
            for lo, hi in WINDOWS:
                for f in FRACTIONS:
                    idx = np.flatnonzero(smask(smpT, k) & (uT < f) & (ET >= lo) & (ET < hi))
                    point = metric_vec(A, idx)
                    sd_a, sd_d = bootstrap(A, B, idx, a.boot, rng)
                    for i, name in enumerate(METRICS):
                        key = f"{sk} {int(lo)}-{int(hi)} {name}"
                        nf = floor[h].get(key, {}).get("sd")
                        regional.append(dict(
                            horn=h, sample=k, window=f"{int(lo)}-{int(hi)}", metric=name, test_fraction=f, N=int(idx.size),
                            r08_value=float(point[i]), stat_sd_r08=float(sd_a[i]), stat_sd_paired_r08_minus_r07=float(sd_d[i]),
                            ellipse_binomial_sd_p065=float(100 * np.sqrt(P_ELL * (1 - P_ELL) / idx.size)) if name == "ellipse" else None,
                            r07_seed_sd=nf, ratio_stat_to_seed=float(sd_a[i] / nf) if nf else None,
                            ratio_paired_to_seed=float(sd_d[i] / nf) if nf else None))
        print(f"[{h}] done", flush=True)

    # ---------- write ----------
    for name, rows in [("split_counts", counts), ("binned_test_counts", binned), ("fraction_summary", summary),
                       ("regional_precision", regional), ("test_fraction_for_target_N", targets)]:
        pl.DataFrame(rows, infer_schema_length=None).write_csv(os.path.join(a.out, f"{name}.csv"))
    plot(binned, a.out)

    md = ["# Test-split statistics, MiniProd 6.1 training_v3 (FHC and RHC)", "",
          f"Split recomputed from the hash (seed {SEED}; test u<{F_TEST:g}, valid u<{F_TEST + F_VALID:g}) and checked against "
          "the stored split column on every row. Candidate fractions are nested subsets u<f of the current test set. "
          "Counts = rows (slices) of the derived split CSV, unweighted, unoscillated.", ""]
    md += ["## Split counts (rows)", "", report.table(
        ["horn", "split", "S1", "S2", "S3", "all", "unique slices (all)", "unique events (all)"],
        [[c["horn"], c["split"]] + [fmt(next(x["rows"] for x in counts if x["horn"] == c["horn"] and x["split"] == c["split"]
                                         and x["sample"] == k)) for k in SAMPLES] + [fmt(c["unique_slices"]), fmt(c["unique_events"])]
         for c in counts if c["sample"] == "all"]), ""]
    md += ["## Per test fraction", "", report.table(
        ["horn", "f", "sample", "N test", "N 1-3", "N 3-6", "worst 1/√N 1-3 (100 MeV)", "median (100 MeV)",
         "worst 1/√N 1-3 (200 MeV)", "median (200 MeV)", "extra train (valid 4%)", "extra train (valid 0)"],
        [[s["horn"], s["test_fraction"], s["sample"], fmt(s["N_test"]), fmt(s["N_test_1to3"]), fmt(s["N_test_3to6"]),
          fmt(s["worst_relerr_1to3_100MeV_pct"]), fmt(s["median_relerr_1to3_100MeV_pct"]),
          fmt(s["worst_relerr_1to3_200MeV_pct"]), fmt(s["median_relerr_1to3_200MeV_pct"]),
          f"+{s['extra_train_pct_valid4']:.1f}%", f"+{s['extra_train_pct_valid0']:.1f}%"] for s in summary]), ""]
    md += ["## Test fraction for a target number of test rows", "", report.table(
        ["horn", "target", "f", "S1", "S2", "S3", "S1 1-3", "S2 1-3", "S3 1-3"],
        [[t["horn"], fmt(t["target_test_rows"]), f"{100 * t['test_fraction']:.2f}%", fmt(t["N_S1"]), fmt(t["N_S2"]),
          fmt(t["N_S3"]), fmt(t["N_S1_1to3"]), fmt(t["N_S2_1to3"]), fmt(t["N_S3_1to3"])] for t in targets]), ""]
    md += ["## Regional precision (pp): bootstrap SD of r08's metric, paired SD of r08 - r07, r07 seed sd", "", report.table(
        ["horn", "sample", "window", "metric", "f", "N", "r08", "stat SD", "paired-Δ SD", "seed sd (r07)", "stat/seed"],
        [[r["horn"], r["sample"], r["window"], r["metric"], r["test_fraction"], fmt(r["N"]), fmt(r["r08_value"]),
          fmt(r["stat_sd_r08"]), fmt(r["stat_sd_paired_r08_minus_r07"]), fmt(r["r07_seed_sd"]),
          fmt(r["ratio_stat_to_seed"])] for r in regional]), ""]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, "summary.json"), json.loads(json.dumps(dict(
        split_counts=counts, fraction_summary=summary, targets=targets, regional=regional), default=float).replace("NaN", "null")),
        sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__)), command=" ".join([sys.executable] + sys.argv),
        inputs=dict(horns=inputs, noise_floor=FLOOR, noise_floor_sha256=sha256_file(FLOOR)),
        settings=dict(seed=SEED, fractions=FRACTIONS, sigma_nominal=SIGMA_NOM, p_ellipse=P_ELL, n_boot=a.boot,
                      bootstrap_seed=20261124,
                      grids={k: [float(x) if np.isfinite(x) else None for x in v] for k, v in GRIDS.items()},
                      ana2024_edges="not defined in pcnumu; 100/200 MeV grids used as the proxy")))
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
