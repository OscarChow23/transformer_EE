"""Contained-muon length distribution of the training set under r08 flattening and the four r11 balanced samplers.

Question (Oscar, 20 Nov): how do the r08 per-sample alpha flattening and the balanced-sampling schemes change the
distribution of contained-muon track length the network is trained on?

Muon length: png.len (cm) of the prong with the highest png.cvnpart.muonid in each event. The dataset has no
event-level muon-length column, so this is a proxy. Shown for all three samples; S3's muon exits the detector, so
its prong length is truncated at the exit (a length of track seen, not the muon's range). S3 added 20 Nov (Oscar).

Schemes (per-event training exposure; no training, no drawing):
  natural   every train event once, weight 1
  r08       PerSampleFlatWeights refitted on the train rows from r08's saved input.json (as the loader does);
            the loss weight is the event's exposure
  A, A-flat8, B2n, Ccap10
            expected draws per epoch from pcnumu/studies/20261120_sampler-trial-spectra/trial_spectra.py:schemes(),
            per (sample, sampling cell); the event's cell is set by its true energy

Population: train split, after the loader's drop_nan_rows over all columns (as target_options.read_counts); the cell
counts are asserted equal to the 19 Nov counts_<horn>.npz the sampler numbers were derived from.

Usage: python muon_length.py --out /data/nova/chow/pcnumu-analysis/studies/20261120_muon-length-by-scheme-fullrange
(first run, S1/S2 only: --out .../20261120_muon-length-by-scheme; second run, S3 added but >25 m clipped into the
 last bin: --out .../20261120_muon-length-by-scheme-s123)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(HERE, "..", "20261119_sampler-target-options"))
sys.path.insert(0, os.path.join(HERE, "..", "20261120_sampler-trial-spectra"))
import target_options as T  # noqa: E402
import trial_spectra as TS  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402

R08 = "/data/nova/chow/pcnumu-runs/r08_per-sample-flat/{}/scorecard/scorecard.json"
SCHEMES = ("natural", "r08", "A", "A-flat8", "B2n", "Ccap10")
NAMES = {"natural": "Natural (unweighted)", "r08": r"r08: per-sample $\alpha$ weights",
         "A": "A: edges, N draws", "A-flat8": "A-flat8: flat to 8 GeV",
         "B2n": "B2n: one pass + extras", "Ccap10": "Ccap10: edges, cap 10"}
SER = {k: style.SERIES[i] for i, k in enumerate(SCHEMES[1:])}  # natural = grey fill
SHOW = (1, 2, 3)
BINS = np.arange(0, 25.01, 0.5)  # m, shape plots (linear y)
BINS_FULL = np.r_[np.arange(0, 25, 0.5), np.arange(25, 260.01, 5.0)]  # m, per-N plots: whole range (max 256 m)
DIAG = 64.0  # m, far-detector space diagonal (about 15.6 x 15.6 x 60 m): longer prongs are unphysical
X_LABEL = r"Muon prong length (m)"


def load(horn):
    import polars as pl
    from transformer_ee.dataloader.pl_dataset import drop_nan_rows, get_polars_df_from_file
    from transformer_ee.utils.weights import create_weighter

    df = drop_nan_rows(get_polars_df_from_file(T.DATA.format(horn)).filter(pl.col("split") == "train"))
    df = df.select(["trueE", "sample", "png.len", "png.cvnpart.muonid"]).with_columns(
        L=pl.col("png.len").str.split(",").list.eval(pl.element().cast(pl.Float64, strict=False)),
        M=pl.col("png.cvnpart.muonid").str.split(",").list.eval(pl.element().cast(pl.Float64, strict=False)))
    assert (df["L"].list.len() == df["M"].list.len()).all()
    df = df.with_columns(mulen=pl.col("L").list.get(pl.col("M").list.arg_max(), null_on_oob=True))
    y = df["trueE"].to_numpy().astype(np.float64)
    s = df["sample"].to_numpy().astype(np.int64)
    mu = df["mulen"].to_numpy().astype(np.float64) / 100.0  # cm -> m; NaN = no prong

    # same population as the sampler numbers
    nf = np.stack([np.bincount(T.fine_index(y[s == k]), minlength=T.NF) for k in T.SAMPLES]).astype(float)
    ref = dict(np.load(TS.COUNTS.format(horn)))
    assert np.array_equal(nf, ref["n_train"]), "train counts differ from counts_<horn>.npz"
    n = T.to_cells(nf)
    rates = TS.schemes(n)
    cell = T.CF[T.fine_index(y)]
    w = {k: rates[k][s - 1, cell] for k in ("natural", "A", "A-flat8", "B2n", "Ccap10")}

    sc = json.load(open(R08.format(horn)))
    cfg_path = os.path.join(sc["model_dir"], "input.json")
    cfg = json.load(open(cfg_path))
    wt = create_weighter(cfg, y, sample=s)
    w["r08"] = wt.getweight(y, s)
    inputs = dict(data=T.DATA.format(horn), data_sha256=str(ref["data_sha256"]), counts=TS.COUNTS.format(horn),
                  counts_sha256=sha256_file(TS.COUNTS.format(horn)), r08_input_json=cfg_path,
                  r08_input_json_sha256=sha256_file(cfg_path))
    return y, s, mu, w, inputs


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, x[o])


def stats(s, mu, w):
    out = {}
    N = float(len(s))
    for k in SCHEMES:
        tot = w[k].sum()
        for smp in SHOW:
            m = (s == smp) & np.isfinite(mu)
            x, ww = mu[m], w[k][m]
            out.setdefault(k, {})[f"S{smp}"] = dict(
                share_of_exposure=float(w[k][s == smp].sum() / tot),
                mean_m=float(np.average(x, weights=ww)), median_m=float(wq(x, ww, 0.5)),
                p10_m=float(wq(x, ww, 0.1)), p90_m=float(wq(x, ww, 0.9)),
                frac_above_5m=float(ww[x > 5].sum() / ww.sum()), frac_above_10m=float(ww[x > 10].sum() / ww.sum()),
                n_events=int(m.sum()), kish_neff=float(ww.sum() ** 2 / (ww ** 2).sum()),
                exposure_per_N=float(ww.sum() / tot))
    out["_N"] = N
    return out


def fig(horn, s, mu, w, out, mode, full=False):
    """mode 'shape': unit area per sample; 'perN': exposure per N draws (every scheme scaled to N in total).
    full: x out to 260 m (every event); otherwise 0-25 m with no overflow bin."""
    fig_, axs = style.figure(3, 1, size=(5.6, 4.4))
    bins = BINS_FULL if full else BINS
    beyond = []
    for ax, smp in zip(axs, SHOW):
        m = (s == smp) & np.isfinite(mu)
        for k in SCHEMES:
            scale = 1.0 / w[k][m].sum() if mode == "shape" else len(s) / w[k].sum()
            h, _ = np.histogram(mu[m], bins, weights=w[k][m] * scale)  # no overflow clipping
            h = h / np.diff(bins)
            if k == "natural":
                ax.stairs(h, bins, fill=True, color=style.MUTED, alpha=0.3, label=NAMES[k])
            else:
                ax.stairs(h, bins, color=SER[k]["color"], ls=SER[k]["ls"], lw=1.8, label=NAMES[k])
        if mode == "perN":
            ax.set_yscale("log")
        if full:
            ax.axvline(DIAG, color=style.MUTED, ls=":", lw=1.2)
        beyond.append(f"S{smp} {int((mu[m] > bins[-1]).sum())}")
        style.labels(ax, X_LABEL, "Fraction per m" if mode == "shape" else "Draws per m per N draws")
        style.header(ax, style.SAMPLE_STYLE[str(smp)]["label"], f"{style.HORN[horn]} · train")
    h, lab = axs[0].get_legend_handles_labels()
    fig_.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, fontsize=11)
    norm = ("Each curve is normalised to unit area within the sample, so only the shape is compared."
            if mode == "shape" else
            "Training exposure per N draws (N = train events, one epoch of A): each scheme's weights are scaled so "
            "the three samples together total N, so curves show how much of the training each length range gets, "
            "including the change in the sample's share. B2n is shown at half its per-epoch value.")
    binning = (f"0.5 m bins from 0 to 25 m; events above 25 m are not shown (no overflow bin): {', '.join(beyond)} "
               f"events; muon_length_{horn}_perN_fullrange shows them" if not full else
               "0.5 m bins to 25 m, then 5 m bins to 260 m, covering every event (longest 256 m); the dotted line is "
               "the far-detector space diagonal (64 m): longer prongs cannot be single straight tracks in the detector "
               "and are reconstruction failures. Isolated steps in the tail are single events")
    style.save(fig_, out, f"muon_length_{horn}_{mode}" + ("_fullrange" if full else ""), caption=f"""
{style.HORN[horn]} train split (split column, after drop_nan_rows), samples S1 (left), S2 (middle) and S3 (right).
S1 and S2 have a contained muon; S3's muon exits, so its prong length is truncated at the detector edge.
x: length of the prong with the highest CVN muon score (png.len), {binning}; events with no prong are left out.
y: event exposure in training per m. {norm}
Schemes: natural = every event once; r08 = PerSampleFlatWeights refitted on the train rows from r08's saved
input.json (loss weight as exposure); A / A-flat8 / B2n / Ccap10 = expected draws per epoch of the four r11 sampler
trials (plans/r08-comparisons-20261119 section 3), which depend only on sample and true-energy cell.
Expected values only: no drawing, no training. Muon length is a proxy (no event-level muon-length variable).
Claim: how each flattening/sampling scheme reshapes the muon-length distribution the network is trained on.""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    style.use()
    me = os.path.abspath(__file__)
    prov = dict(script=os.path.relpath(me, REPO), code=code_version(),
                code_hashes=code_hashes(me, os.path.abspath(T.__file__), os.path.abspath(TS.__file__)),
                command=" ".join([sys.executable] + sys.argv), inputs={},
                muon_length="png.len (cm -> m) of the prong with max png.cvnpart.muonid")
    data = {}
    for horn in ("fhc", "rhc"):
        y, s, mu, w, inp = load(horn)
        prov["inputs"][horn] = inp
        prov["inputs"][horn]["n_no_prong"] = int((~np.isfinite(mu)).sum())
        data[horn] = (s, mu, w)
    os.makedirs(a.out)
    summary = {}
    lines = []
    for horn, (s, mu, w) in data.items():
        for mode in ("shape", "perN"):
            fig(horn, s, mu, w, a.out, mode)
        fig(horn, s, mu, w, a.out, "perN", full=True)
        st = stats(s, mu, w)
        summary[horn] = st
        lines.append(f"\n## {horn.upper()} (N = {st['_N']:,.0f} train events)\n")
        rows = [[k, f"S{smp}", f"{100*v['share_of_exposure']:.0f}%", f"{v['mean_m']:.2f}", f"{v['median_m']:.2f}",
                 f"{v['p10_m']:.2f}", f"{v['p90_m']:.2f}", f"{100*v['frac_above_5m']:.1f}%",
                 f"{100*v['frac_above_10m']:.2f}%", f"{v['n_events']:,}", f"{v['kish_neff']:,.0f}"]
                for smp in SHOW for k in SCHEMES for v in [st[k][f"S{smp}"]]]
        lines.append(report.table(["scheme", "sample", "sample share", "mean m", "median m", "p10 m", "p90 m",
                                   "> 5 m", "> 10 m", "events", "Kish n_eff"], rows))
    report.write_json(os.path.join(a.out, "summary.json"), summary, sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), prov)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("# Muon prong length under each training scheme (exposure-weighted, train split)\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
