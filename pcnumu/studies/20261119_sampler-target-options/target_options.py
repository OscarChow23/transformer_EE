"""Which balanced-sampling target? Expected draws per event under each option, from the train counts alone.

No training: every number follows from the train/valid event counts per (true-energy bin, sample).
Options (draws per event depend only on the event's cell = Alex's bin x sample):
  natural    one shuffled pass, every event once (today's sampler, unit weights)
  flat8      Alex 12 Nov Step 1: bin chosen in proportion to width (0.25 GeV 1-5, 0.5 GeV 5-8, under/overflow 0.5),
             a sample uniformly within the bin, an event uniformly within (bin, sample). "A" = N draws/epoch with
             replacement; "B-full" = the same shape as one pass + extra draws (every event >= 1), so a longer epoch.
  b2n        one pass + extra sparse draws up to a common level per GeV, level chosen so the epoch has 2N draws
  edges      each sample flat (equal draws per GeV, same level for all samples) from 1 GeV to its own upper edge;
             between its edge and 8 GeV each event keeps the draw rate of the last flat bin (no step at the edge);
             in the underflow (<1) and overflow (>=8) cells each event gets the smaller of the nearest flat bin's rate
             and the rate that gives the cell 0.5 GeV worth of draws at this option's own flat level (Alex's tail
             width, but at the edges level, not at flat8's normalisation), so S3's long tail above 8 GeV is not
             boosted; S2 below 1 GeV still repeats ~70-80x per N draws (its nearest flat bin's rate)
Repetition is compared per N draws (N = train events = one current epoch of compute), so options with different
epoch lengths are compared at equal compute.

Usage: python target_options.py --out /data/nova/chow/pcnumu-analysis/studies/20261119_sampler-target-options
       [--counts <out>/counts_<horn>.npz from an earlier run, to skip reading the CSVs]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402

DATA = ("/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived/"
        "dataset_transformer_ee_fd_{}_nonswap_training_v3_split_v3features.csv")
WEIGHT_CFG = {  # saved input.json of the runs whose loss-weight shares are shown for reference
    "r05": {"fhc": "/data/nova/chow/transformerEE/runs/pc-numu/fhc/pcnumu_fhc_r05_v3data-allsamples_v3features_20261029/"
                   "model_6db92fccf53484d786f0c76dbc5a2ed9/input.json",
            "rhc": "/data/nova/chow/transformerEE/runs/pc-numu/rhc/pcnumu_rhc_r05_v3data-allsamples_v3features_20261029/"
                   "model_6d64aa3fca02cf0641e52337a4d80ca9/input.json"},
    "r09": {"fhc": "/data/nova/chow/pcnumu-runs/r09_per-sample-flat-r05shares/fhc/model_2db45e46594451ed9ade0b2963b65d1d/input.json",
            "rhc": "/data/nova/chow/pcnumu-runs/r09_per-sample-flat-r05shares/rhc/model_af4f0978d2401b859c33751fa0925216/input.json"},
}
SAMPLES = (1, 2, 3)
DEFAULT_EDGES = {1: 5.0, 2: 6.0, 3: 8.0}
SCAN_EDGES = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
BATCH = 2048

# Fine (display) bins: 0.25 GeV from 0 to 10 GeV, plus one bin for >= 10 GeV. Every cell edge is on this grid.
FINE = np.arange(0, 10.0001, 0.25)
NF = len(FINE)  # 40 bins of 0.25 GeV + 1 overflow bin (index 40)
# Cells: 0 = underflow (<1), 1..16 = 0.25 GeV bins 1-5, 17..22 = 0.5 GeV bins 5-8, 23 = overflow (>=8)
CELL_LO = np.r_[0.0, np.arange(1, 5, 0.25), np.arange(5, 8, 0.5), 8.0]
CELL_HI = np.r_[1.0, np.arange(1.25, 5.01, 0.25), np.arange(5.5, 8.01, 0.5), np.inf]
WIDTH = np.r_[0.5, np.full(16, 0.25), np.full(6, 0.5), 0.5]  # Alex's effective sampling widths
NC = len(WIDTH)
INNER = np.arange(1, NC - 1)  # the 1-8 GeV cells


def cell_of_fine():
    k = np.arange(NF)
    lo = np.r_[FINE[:-1], 10.0]
    c = np.searchsorted(CELL_LO, lo, side="right") - 1
    assert (c[k < 4] == 0).all() and (c[k >= 32] == NC - 1).all() and c[4] == 1 and c[19] == 16 and c[20] == c[21] == 17
    return c


CF = cell_of_fine()


def fine_index(y):
    return np.clip(np.floor(y / 0.25).astype(np.int64), 0, NF - 1)


# ---------------------------------------------------------------- reading
def read_counts(horn):
    """Train/valid counts per (sample, fine bin) on the loader's own population, plus r05/r09 loss-weight sums."""
    import polars as pl
    from transformer_ee.dataloader.pl_dataset import drop_nan_rows, get_polars_df_from_file
    from transformer_ee.utils.weights import create_weighter

    df = get_polars_df_from_file(DATA.format(horn))
    out = {"data_sha256": np.array(sha256_file(DATA.format(horn)))}
    for split in ("train", "valid"):
        part = drop_nan_rows(df.filter(pl.col("split") == split)).select(["trueE", "sample"])  # all columns, as the loader
        y, s = part["trueE"].to_numpy().astype(np.float64), part["sample"].to_numpy().astype(np.int64)
        assert np.isfinite(y).all() and (y > 0).all() and set(np.unique(s)) <= set(SAMPLES)
        out[f"n_{split}"] = np.stack([np.bincount(fine_index(y[s == k]), minlength=NF) for k in SAMPLES]).astype(float)
        if split == "train":
            for run, paths in WEIGHT_CFG.items():
                cfg = json.load(open(paths[horn]))
                out[f"cfg_sha256_{run}"] = np.array(sha256_file(paths[horn]))
                w = create_weighter(cfg, y, sample=s)
                ww = w.getweight(y, s) if getattr(w, "needs_sample", False) else w.getweight(y)
                out[f"w_{run}"] = np.stack([np.bincount(fine_index(y[s == k]), ww[s == k], minlength=NF) for k in SAMPLES])
    return out


def to_cells(fine):
    """(3, NF) per fine bin -> (3, NC) per cell."""
    out = np.zeros((fine.shape[0], NC))
    for k in range(NF):
        out[:, CF[k]] += fine[:, k]
    return out


# ---------------------------------------------------------------- options: draws per event per epoch, per cell
def rate_flat8(n):
    N = n.sum()
    npop = (n > 0).sum(0)
    p = np.where(n > 0, WIDTH / WIDTH[npop > 0].sum() / np.maximum(npop, 1), 0.0)  # cell probability
    return np.where(n > 0, N * p / np.where(n > 0, n, 1), 0.0)


def rate_b(n, total):
    """One pass + extra draws up to a common level L per GeV per sample: cell draws max(n, L*width), sum = total."""
    occ = n > 0
    f = lambda L: np.where(occ, np.maximum(n, L * WIDTH), 0.0).sum()
    lo, hi = 0.0, (n / WIDTH).max()
    while f(hi) < total:
        hi *= 2
    assert f(lo) <= total
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < total else (lo, mid)
    L = 0.5 * (lo + hi)
    return np.where(occ, np.maximum(n, L * WIDTH) / np.where(occ, n, 1), 0.0), L


def rate_edges(n, edges):
    """Each sample flat from 1 GeV to edges[s]; edge-8 GeV: last flat cell's rate; under/overflow: the smaller of
    the nearest flat cell's rate and Alex's 0.5 GeV-width rate. Total = N draws."""
    r = np.zeros_like(n)
    nz = np.where(n > 0, n, 1)
    for i, k in enumerate(SAMPLES):
        flat = INNER[CELL_HI[INNER] <= edges[k] + 1e-9]
        assert flat.size and (n[i, flat] > 0).all(), f"S{k}: empty flat cell"
        r[i, flat] = WIDTH[flat] / n[i, flat]  # level 1 draw per GeV, scaled below
        r[i, :flat[0]] = r[i, flat[0]]
        r[i, flat[-1] + 1:] = r[i, flat[-1]]
        for c in (0, NC - 1):
            r[i, c] = min(r[i, c], WIDTH[c] / nz[i, c])
    r[n == 0] = 0.0
    return r * n.sum() / (r * n).sum()


def options(n):
    N = n.sum()
    r_b2n, L2 = rate_b(n, 2 * N)
    r_f8 = rate_flat8(n)
    r_ed = rate_edges(n, DEFAULT_EDGES)
    return {"natural": np.where(n > 0, 1.0, 0.0), "flat8": r_f8, "b2n": r_b2n, "edges": r_ed}, L2


def self_check(n, opt, L2):
    N = n.sum()
    tot = {k: (r * n).sum() for k, r in opt.items()}
    assert np.isclose(tot["natural"], N) and np.isclose(tot["flat8"], N) and np.isclose(tot["edges"], N)
    assert np.isclose(tot["b2n"], 2 * N, rtol=1e-6)
    dpg = opt["flat8"] * n / WIDTH  # draws per GeV per sample in each cell
    assert np.allclose(dpg[:, INNER], dpg[0, 1]), "flat8 not flat over 1-8 GeV for every sample"
    assert (n > 0).all() and np.isclose(dpg[0, 1], N / WIDTH.sum() / 3), "flat8 level (no empty cells)"
    assert np.allclose(opt["flat8"][:, [0, NC - 1]] * n[:, [0, NC - 1]], N / 48), "flat8 under/overflow: N/48 per sample"
    b = opt["b2n"]
    assert b[n > 0].min() >= 1 - 1e-9
    boosted = (b > 1 + 1e-9)
    assert np.allclose((b * n / WIDTH)[boosted], L2), "b2n boosted cells not at the common level"
    assert (n[~boosted] >= L2 * np.broadcast_to(WIDTH, n.shape)[~boosted] * (1 - 1e-9)).all(), "b2n unboosted below level"
    e = opt["edges"]
    for i, k in enumerate(SAMPLES):
        flat = INNER[CELL_HI[INNER] <= DEFAULT_EDGES[k] + 1e-9]
        lvl = (e * n / WIDTH)[i, flat]
        assert np.allclose(lvl, lvl[0]), f"edges: S{k} not flat inside its range"
        post = np.arange(flat[-1] + 1, NC - 1)  # cells between the edge and 8 GeV
        assert np.allclose(e[i, post], e[i, flat[-1]]), f"edges: S{k} rate not held from its edge to 8 GeV"
        lev = lvl[0]  # this option's flat level, draws per GeV
        for c, near in ((0, flat[0]), (NC - 1, flat[-1])):
            assert np.isclose(e[i, c], min(e[i, near], lev * WIDTH[c] / n[i, c])), f"edges: S{k} cap in cell {c}"
    lv = [(e * n / WIDTH)[i, 1] for i in range(3)]
    assert np.allclose(lv, lv[0]), "edges: samples not at the same level"


def toy_check():
    """Small hand-checkable case: 2 inner cells used, one empty cell, flat8 redistributes within the bin."""
    n = np.zeros((3, NC)); n[:, 1] = [100, 10, 1]; n[:2, 2] = [50, 5]  # cell 2: S3 empty
    n[:, 0] = 1; n[:, 3:] = 1
    r = rate_flat8(n)
    p1 = r[:, 1] * n[:, 1] / n.sum()
    p2 = r[:2, 2] * n[:2, 2] / n.sum()
    assert np.allclose(p1, p1[0]) and np.allclose(p2, p2[0]) and np.isclose(p2[0], 1.5 * p1[0]), "npop handling"
    assert r[2, 2] == 0
    m = n.copy(); m[:, 3] = 0  # a fully empty 0.25 GeV bin: its width drops out, the rest renormalise
    q = rate_flat8(m) * m / m.sum()
    assert np.isclose(q.sum(), 1) and (q[:, 3] == 0).all() and np.isclose(q[:, 1].sum(), 0.25 / 7.75), "empty bin"
    rb, L = rate_b(m, 2 * m.sum())
    assert np.isclose((rb * m).sum(), 2 * m.sum()) and (rb[:, 3] == 0).all(), "b2n with an empty bin"


# ---------------------------------------------------------------- figures
NAMES = {"natural": "Natural (one pass, unweighted)", "flat8": "Flat to 8 GeV (A or B-full)",
         "b2n": "One pass + extras, 2N draws (B-2N)",
         "edges": "Flat to per-sample edge (S1 5, S2 6, S3 8 GeV)"}
ORDER = ("natural", "flat8", "b2n", "edges")
SER = {k: style.SERIES[i] for i, k in enumerate(ORDER)}


def top_legend(fig, ax):
    """One legend above a row of panels, so it never covers data."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(lab), fontsize=11)


def stairs_kw(k):
    return dict(color=SER[k]["color"], ls=SER[k]["ls"], lw=1.8)


def per_N(opt, n):
    return {k: r * n.sum() / (r * n).sum() for k, r in opt.items()}


def fig_spectrum(horn, nf, rN, out, frac10):
    fig, axs = style.figure(3, 1, size=(5.2, 4.4))
    x = FINE
    for i, k in enumerate(SAMPLES):
        ax = axs[i]
        for o in ORDER:
            d = nf[i, :NF - 1] * rN[o][i, CF[:NF - 1]] / 0.25
            ax.stairs(np.where(d > 0, d, np.nan), x, label=NAMES[o], **stairs_kw(o))
        ax.set_yscale("log")
        style.labels(ax, style.E_TRUE, "Draws per GeV per N draws" if i == 0 else None)
        ax.set_xlim(0, 10)
        style.header(ax, style.SAMPLE_STYLE[str(k)]["label"], style.HORN[horn])
    top_legend(fig, axs[0])
    style.save(fig, out, f"p1_training_spectrum_{horn}", caption=f"""
{style.HORN[horn]} train split (split column, per-sample 76%), one panel per sample. Expected training draws per GeV of
true energy, per N draws (N = number of train events = one current epoch), in 0.25 GeV bins from 0 to 10 GeV
(events at 10 GeV and above are not shown; as fractions of each sample's raw train events: {frac10}). Options: natural one shuffled pass; flat to 8 GeV (Alex 12 Nov
Step 1: bin probability proportional to width, 0.25 GeV for 1-5 GeV and 0.5 GeV for 5-8 GeV, under/overflow 0.5 GeV,
a third of each bin per sample; A and B-full have this same shape); one pass plus extra sparse draws with 2N draws
per epoch, shown per N draws; each sample flat from 1 GeV to its own edge (S1 5, S2 6, S3 8 GeV) with the per-event
rate held constant from the edge to 8 GeV, and below 1 GeV / above 8 GeV the smaller of that rate and 0.5 GeV worth of
draws at this option's own flat level.
Draws per event are constant within each sampling cell, so inside a 0.5 GeV cell (5-8 GeV) the spectrum keeps the
sample's natural slope across the two 0.25 GeV display bins (the saw-tooth); the underflow and overflow cells keep the
natural shape across 0-1 GeV and above 8 GeV. Expected values computed from the train counts, no sampling and no training.
Claim: what the network would be trained on under each option.""")


def fig_repetition(horn, n, rN, out):
    fig, axs = style.figure(3, 1, size=(5.2, 4.4))
    for i, k in enumerate(SAMPLES):
        ax = axs[i]
        for o in ORDER:
            r = np.where(n[i, CF[:NF - 1]] > 0, rN[o][i, CF[:NF - 1]], np.nan)
            ax.stairs(r, FINE, label=NAMES[o], **stairs_kw(o))
        for g in (10, 50):
            ax.axhline(g, color=style.MUTED, lw=0.8, ls=":")
        ax.set_yscale("log")
        style.labels(ax, style.E_TRUE, "Draws per event per N draws" if i == 0 else None)
        ax.set_xlim(0, 10)
        style.header(ax, style.SAMPLE_STYLE[str(k)]["label"], style.HORN[horn])
    top_legend(fig, axs[0])
    style.save(fig, out, f"p2_repetition_{horn}", caption=f"""
{style.HORN[horn]} train split, one panel per sample. Expected number of times each event is drawn per N draws
(N = number of train events, i.e. at the compute of one current epoch), constant within each sampling cell
(0.25 GeV bins 1-5 GeV, 0.5 GeV bins 5-8 GeV; the underflow cell <1 GeV and overflow cell >=8 GeV are drawn over
0-1 and 8-10 GeV). Dotted guides at 10 and 50 draws. Same options as p1; A and B-full coincide at equal compute;
B-2N is shown per N draws (half its per-epoch value). Expected values from the train counts, no training.
Claim: where each option repeats events heavily (memorisation risk).""")


def fig_edge_scan(horn, n, out):
    fig, ax = style.figure()
    res = {}
    for i, k in enumerate(SAMPLES):
        ys = []
        for E in SCAN_EDGES:
            ed = dict(DEFAULT_EDGES); ed[k] = E
            r = rate_edges(n, ed)
            ys.append(r[i][n[i] > 0].max())
        res[k] = ys
        ax.plot(SCAN_EDGES, ys, **style.SAMPLE_STYLE[str(k)])
    for g in (10, 50):
        ax.axhline(g, color=style.MUTED, lw=0.8, ls=":")
    ax.set_yscale("log")
    style.labels(ax, "Upper edge of the flat range (GeV)", "Max draws per event per N draws")
    style.tag(ax, style.HORN[horn])
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=10)
    style.save(fig, out, f"p3_edge_scan_{horn}", caption=f"""
{style.HORN[horn]} train split. For each sample, the largest expected number of draws of any one of its events per
N draws (N = train events), as that sample's flat range is extended from 1 GeV to the upper edge on the x axis, with
the other samples at the default edges (S1 5, S2 6, S3 8 GeV); the common normalisation is recomputed at each point,
so each curve answers a one-edge-at-a-time question. Flat = equal draws per GeV, same level for all samples; from the
edge to 8 GeV each event keeps the last flat bin's rate; under/overflow cells get the smaller of the nearest flat bin's
rate and 0.5 GeV worth of draws at the flat level; total N draws. Dotted guides at 10 and 50.
Expected values from the train counts, no training. Claim: how far up each sample can be flat before
repetition rises steeply.""")
    return res


def fig_shares(horn, n, rN, wsum, out):
    labels, sample_sh, range_sh = [], [], []
    rng_cells = {"<1": [0], "1-5": list(range(1, 17)), "5-8": list(range(17, 23)), ">=8": [23]}
    for o in ORDER:
        d = rN[o] * n
        labels.append(NAMES[o].split(" (")[0] if o != "edges" else "Per-sample edges")
        sample_sh.append(d.sum(1) / d.sum())
        range_sh.append([d[:, c].sum() / d.sum() for c in rng_cells.values()])
    for run in ("r05", "r09"):
        wc = to_cells(wsum[run])
        labels.append(f"{run} loss weights")
        sample_sh.append(wc.sum(1) / wc.sum())
        range_sh.append([wc[:, c].sum() / wc.sum() for c in rng_cells.values()])
    sample_sh, range_sh = np.array(sample_sh), np.array(range_sh)
    fig, axs = style.figure(2, 1, size=(6.4, 4.8))
    xs = np.arange(len(labels))
    for ax, sh, names, cols in ((axs[0], sample_sh, [style.SAMPLE_STYLE[str(k)]["label"].split(":")[0] for k in SAMPLES],
                                 [style.SAMPLE_FILL[str(k)] for k in SAMPLES]),
                                (axs[1], range_sh, [f"{r} GeV" for r in rng_cells], style.BARS)):
        bottom = np.zeros(len(labels))
        for j, (nm, col) in enumerate(zip(names, cols)):
            ax.bar(xs, 100 * sh[:, j], bottom=bottom, color=col, label=nm, width=0.7)
            for x0, b0, v in zip(xs, bottom, 100 * sh[:, j]):
                if v >= 5:
                    ax.text(x0, b0 + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8)
            bottom += 100 * sh[:, j]
        ax.set_xticks(xs, labels, rotation=35, ha="right", fontsize=9)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylim(0, 100)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=len(names), fontsize=9, handlelength=1)
        style.labels(ax, None, "Share of draws or loss weight (%)")
    style.save(fig, out, f"p4_shares_{horn}", caption=f"""
{style.HORN[horn]} train split. Left: share of training going to each sample; right: share by true-energy range.
For the sampling options this is the share of expected draws (A and B variants of one target have the same shares;
B-2N is shown at its 2N budget, and a different budget would change its shape);
for r05 and r09 it is the share of the total loss weight on the train rows (their saved input.json weight blocks
refitted on the same rows), shown for reference. Numbers are percent, labelled when at least 5%.
Claim: how each option re-divides training between samples and energy ranges.""")
    return labels, sample_sh, range_sh


def fig_coverage(horn, n, opt, out):
    fig, axs = style.figure(3, 1, size=(5.2, 4.4))
    N = n.sum()
    for i, k in enumerate(SAMPLES):
        ax = axs[i]
        for o in ("flat8", "edges"):
            p = 1 - (1 - opt[o][i] / N) ** N  # P(event drawn at least once) in N draws with replacement
            ax.stairs(np.where(n[i, CF[:NF - 1]] > 0, 100 * p[CF[:NF - 1]], np.nan), FINE,
                      label=NAMES[o].replace(" (A or B-full)", "") + " - A", **stairs_kw(o))
        ax.stairs(np.where(n[i, CF[:NF - 1]] > 0, 100.0, np.nan), FINE, label="One-pass schemes (natural, any B)",
                  **stairs_kw("natural"))
        ax.set_ylim(0, 105)
        style.labels(ax, style.E_TRUE, "Events used per epoch (%)" if i == 0 else None)
        ax.set_xlim(0, 10)
        style.header(ax, style.SAMPLE_STYLE[str(k)]["label"], style.HORN[horn])
    top_legend(fig, axs[0])
    style.save(fig, out, f"p5_coverage_{horn}", caption=f"""
{style.HORN[horn]} train split, one panel per sample. Percentage of events drawn at least once in one epoch of N draws
with replacement (N = train events), 1-(1-r/N)^N with r the expected draws per event, for the fixed-length
sampler (A) under the flat-to-8 GeV and per-sample-edge targets. Every one-pass scheme (natural, B-2N, B-full,
edges B) uses every event each epoch (100%). Expected values from the train counts, no training.
Claim: how many common events a fixed-length sampler leaves out of each epoch.""")


def table(horn, n, nv, opt, L2):
    N = n.sum()
    rows, facts = [], {}
    peak = (0, 4)  # S1, cell 1.75-2.00 GeV
    assert CELL_LO[peak[1]] == 1.75

    def row(name, r, one_pass):
        tot = (r * n).sum()
        seen = N if one_pass else (n * (1 - (1 - r / tot) ** tot)).sum()  # A: P(drawn >= 1) in tot draws
        w = np.where(nv > 0, r, 0.0)  # validation weighted like training: each valid event gets its cell's rate
        ess = (w * nv).sum() ** 2 / (w ** 2 * nv).sum()
        rN = r * N / tot
        f = dict(draws_per_epoch=tot, draws_over_N=tot / N, batches=int(np.ceil(tot / BATCH)), used_frac=seen / N,
                 max_per_epoch=r[n > 0].max(), max_per_N=rN[n > 0].max(), s1_peak_per_N=rN[peak],
                 valid_ess=ess, valid_ess_frac=ess / nv.sum())
        facts[name] = f
        rows.append([name, f"{tot:,.0f} ({tot / N:.1f} N)", f"{f['batches']:,}", f"{100 * f['used_frac']:.0f}%",
                     f"{f['max_per_epoch']:,.0f}", f"{f['max_per_N']:,.0f}", f"{f['s1_peak_per_N']:.2f}",
                     f"{ess:,.0f} ({100 * f['valid_ess_frac']:.1f}%)"])

    row("Natural (one shuffled pass)", opt["natural"], True)
    row("Flat to 8 GeV, A (N draws, with replacement)", opt["flat8"], False)
    m = opt["flat8"][n > 0].min()
    row("Flat to 8 GeV, B-full (one pass + extras)", opt["flat8"] / m, True)
    row("One pass + extras, 2N draws (B-2N)", opt["b2n"], True)
    row("Per-sample edges, A (N draws, with replacement)", opt["edges"], False)
    m = opt["edges"][n > 0].min()
    row("Per-sample edges, B (one pass + extras)", opt["edges"] / m, True)
    hdr = ["Option", "Draws per epoch", f"Batches of {BATCH}", "Events used per epoch", "Max draws per event per epoch",
           "Max draws per event per N draws", "S1 1.75-2 GeV draws per event per N", "Valid ESS if weighted the same"]
    txt = (f"## {style.HORN[horn]}: N = {N:,.0f} train events, {nv.sum():,.0f} valid events\n\n" + report.table(hdr, rows)
           + f"\n\nB-2N level: {L2:,.0f} draws per GeV per sample per epoch. Edges: S1 {DEFAULT_EDGES[1]}, S2 {DEFAULT_EDGES[2]}, "
           f"S3 {DEFAULT_EDGES[3]} GeV.\n")
    return txt, facts


def cell_table(horn, n, opt):
    """Per (cell, sample) numbers behind the plots."""
    N = n.sum()
    hdr = ["Bin (GeV)", "Train events S1/S2/S3"] + [f"{NAMES[o]}: draws per event per N, S1/S2/S3" for o in ORDER[1:]]
    rows = []
    for c in range(NC):
        lab = "<1" if c == 0 else (">=8" if c == NC - 1 else f"{CELL_LO[c]:.2f}-{CELL_HI[c]:.2f}")
        cells = []
        for o in ORDER[1:]:
            rN = opt[o] * N / (opt[o] * n).sum()
            cells.append("/".join(f"{v:.2f}" if v < 10 else f"{v:,.0f}" for v in rN[:, c]))
        rows.append([lab, "/".join(f"{int(v):,}" for v in n[:, c])] + cells)
    return f"## {style.HORN[horn]} per bin\n\n" + report.table(hdr, rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", help="directory with counts_<horn>.npz from an earlier run of this script")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    toy_check()
    style.use()
    os.makedirs(a.out)
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
                code_hashes=code_hashes(os.path.abspath(__file__)), command=" ".join([sys.executable] + sys.argv),
                inputs={}, weight_configs={})
    md, facts = ["# Balanced-sampling target options (expected values from train counts; no training)\n"], {}
    for horn in ("fhc", "rhc"):
        if a.counts:
            src = os.path.join(a.counts, f"counts_{horn}.npz")
            d = dict(np.load(src))
            prov["inputs"][horn] = dict(counts_from=src, counts_sha256=sha256_file(src))
        else:
            d = read_counts(horn)
        # hashes recorded when the CSV was read, so a cached rerun still names the exact inputs
        prov["inputs"][horn] = dict(prov["inputs"].get(horn, {}), data_path=DATA.format(horn), data_sha256=str(d["data_sha256"]))
        prov["weight_configs"][horn] = {r: dict(path=p[horn], sha256=str(d[f"cfg_sha256_{r}"])) for r, p in WEIGHT_CFG.items()}
        np.savez(os.path.join(a.out, f"counts_{horn}.npz"), **d)
        nf, nvf = d["n_train"], d["n_valid"]
        n, nv = to_cells(nf), to_cells(nvf)
        opt, L2 = options(n)
        self_check(n, opt, L2)
        rN = per_N(opt, n)
        frac10 = ", ".join(f"S{k} {100 * nf[i, NF - 1] / nf[i].sum():.1f}%" for i, k in enumerate(SAMPLES))
        fig_spectrum(horn, nf, rN, a.out, frac10)
        fig_repetition(horn, n, rN, a.out)
        scan = fig_edge_scan(horn, n, a.out)
        lab, ssh, rsh = fig_shares(horn, n, rN, {r: d[f"w_{r}"] for r in WEIGHT_CFG}, a.out)
        fig_coverage(horn, n, opt, a.out)
        txt, f = table(horn, n, nv, opt, L2)
        md += [txt, cell_table(horn, n, opt),
               "Edge scan, max draws per event per N (edges " + ", ".join(f"{e:g}" for e in SCAN_EDGES) + " GeV): "
               + "; ".join(f"S{k} " + ", ".join(f"{v:,.0f}" for v in ys) for k, ys in scan.items()) + "\n"]
        facts[horn] = dict(table=f, edge_scan={f"S{k}": dict(zip(map(str, SCAN_EDGES), ys)) for k, ys in scan.items()},
                           shares={l: dict(samples=s.tolist(), ranges=r.tolist()) for l, s, r in zip(lab, ssh, rsh)},
                           n_train=float(n.sum()), n_valid=float(nv.sum()))
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    report.write_json(os.path.join(a.out, "summary.json"), facts, sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), prov)
    print("\n".join(md))


if __name__ == "__main__":
    main()
