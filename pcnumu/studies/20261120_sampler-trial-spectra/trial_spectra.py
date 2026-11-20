"""Expected training spectrum of the four r11 sampler trials, per sample, from the train counts alone (no training).

The four trials of plans/r08-comparisons-20261119/plan.md section 3:
  A        per-sample-edge target (S1 5, S2 6, S3 8 GeV; rate_edges), N draws per epoch with replacement
  A-flat8  Alex's flat-to-8 GeV target (rate_flat8), N draws per epoch with replacement
  B2n      edges target; every event once plus extra draws towards the target, 2N draws per epoch:
           cell draws max(n, lam * target), lam set so the epoch has 2N draws
  Ccap10   edges target; each event's expected draws per epoch capped at 10, renormalised to N:
           min(lam * rate_edges, 10), lam set so the epoch has N draws
B2n and Ccap10 are defined as in the scratch script that produced the plan's exposure table; this script
re-derives that table and asserts the plan's numbers before plotting.

Usage: python trial_spectra.py --out /data/nova/chow/pcnumu-analysis/studies/20261120_sampler-trial-spectra
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(HERE, "..", "20261119_sampler-target-options"))
import target_options as T  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402

COUNTS = "/data/nova/chow/pcnumu-analysis/studies/20261119_sampler-target-options/counts_{}.npz"
CAP = 10.0
ORDER = ("natural", "A", "A-flat8", "B2n", "Ccap10")
NAMES = {"natural": "Natural (one pass, unweighted)",
         "A": "A: edges, N draws",
         "A-flat8": "A-flat8: flat to 8 GeV, N draws",
         "B2n": "B2n: edges, one pass + extras, 2N draws",
         "Ccap10": "Ccap10: edges, N draws, cap 10"}
SER = {k: style.SERIES[i] for i, k in enumerate(ORDER)}


def solve(f, total):
    """Scale lam with f(lam) = total; f increasing."""
    lo, hi = 0.0, 1.0
    while f(hi) < total:
        hi *= 2
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) < total else (lo, m)
    return 0.5 * (lo + hi)


def schemes(n):
    """Expected draws per event per epoch, per (sample, cell)."""
    N, occ = n.sum(), n > 0
    rA = T.rate_edges(n, T.DEFAULT_EDGES)
    tgt = rA * n
    lb = solve(lambda l: np.where(occ, np.maximum(n, l * tgt), 0).sum(), 2 * N)
    rB = np.where(occ, np.maximum(n, lb * tgt) / np.where(occ, n, 1), 0.0)
    lc = solve(lambda l: (np.minimum(l * rA, CAP) * n).sum(), N)
    return {"natural": np.where(occ, 1.0, 0.0), "A": rA, "A-flat8": T.rate_flat8(n), "B2n": rB,
            "Ccap10": np.minimum(lc * rA, CAP)}


def facts(n, r):
    N, occ = n.sum(), n > 0
    tot = {k: (v * n).sum() for k, v in r.items()}
    out = {}
    for k, v in r.items():
        one_pass = k in ("natural", "B2n")
        used = 1.0 if one_pass else (n * (1 - np.exp(-v))).sum() / N
        share = (v * n).sum(1) / tot[k]
        miss = 0.0
        if k in ("B2n", "Ccap10"):  # target draws missing vs A, at equal total
            miss = np.clip(r["A"] * n - v * N / tot[k] * n, 0, None).sum() / N
        out[k] = dict(draws_over_N=tot[k] / N, max_per_epoch=float(v[occ].max()), used=used,
                      s1_peak_per_epoch=float(v[0, 4]), shares=share.tolist(), target_missing=miss)
    return out


def check_against_plan(horn, f):
    """The plan's exposure table (section 3), FHC and RHC."""
    exp = {"fhc": dict(A=78, F=965, B=111), "rhc": dict(A=84, F=3000, B=125)}[horn]
    assert round(f["A"]["max_per_epoch"]) == exp["A"], f["A"]["max_per_epoch"]
    assert abs(f["A-flat8"]["max_per_epoch"] / exp["F"] - 1) < 0.05, f["A-flat8"]["max_per_epoch"]
    assert round(f["B2n"]["max_per_epoch"]) == exp["B"], f["B2n"]["max_per_epoch"]
    assert np.isclose(f["Ccap10"]["max_per_epoch"], CAP)
    assert np.isclose(f["B2n"]["draws_over_N"], 2, rtol=1e-6)
    if horn == "fhc":
        for k, s in (("A", (24, 35, 41)), ("A-flat8", (33, 33, 33)), ("B2n", (44, 25, 31)), ("Ccap10", (31, 21, 48))):
            assert tuple(round(100 * x) for x in f[k]["shares"]) == s, (k, f[k]["shares"])
        assert round(100 * f["B2n"]["target_missing"]) == 25 and round(100 * f["Ccap10"]["target_missing"]) == 18


def fig_spectrum(horn, nf, r, out, per):
    """per = 'N' (equal compute: every scheme scaled to N draws) or 'epoch' (draws in one epoch as trained)."""
    n = T.to_cells(nf)
    N = n.sum()
    fig, axs = style.figure(3, 1, size=(5.2, 4.4))
    for i, k in enumerate(T.SAMPLES):
        ax = axs[i]
        for o in ORDER:
            v = r[o] * (N / (r[o] * n).sum() if per == "N" else 1.0)
            d = nf[i, :T.NF - 1] * v[i, T.CF[:T.NF - 1]] / 0.25
            ax.stairs(np.where(d > 0, d, np.nan), T.FINE, label=NAMES[o], color=SER[o]["color"], ls=SER[o]["ls"], lw=1.8)
        ax.set_yscale("log")
        style.labels(ax, style.E_TRUE, ("Draws per GeV per N draws" if per == "N" else "Draws per GeV per epoch")
                     if i == 0 else None)
        ax.set_xlim(0, 10)
        style.header(ax, style.SAMPLE_STYLE[str(k)]["label"], style.HORN[horn])
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11)
    norm = ("per N draws (N = train events = one epoch of A); every scheme scaled to N draws, so B2n is shown at half "
            "its per-epoch value and the curves compare equal compute" if per == "N" else
            "per epoch as trained: N draws for A, A-flat8 and Ccap10, 2N for B2n (B2n runs 25 epochs, the others 50)")
    style.save(fig, out, f"trial_spectrum_{horn}_per{per}", caption=f"""
{style.HORN[horn]} train split (split column), one panel per sample. Expected training draws per GeV of true energy,
{norm}, in 0.25 GeV bins from 0 to 10 GeV (events at 10 GeV and above not shown). The four r11 sampler trials of
plans/r08-comparisons-20261119 section 3, with the natural one-pass spectrum for reference:
A = per-sample-edge target (each sample flat from 1 GeV to S1 5 / S2 6 / S3 8 GeV, rate held to 8 GeV, capped
under/overflow), N draws with replacement; A-flat8 = Alex's flat to 8 GeV, N draws with replacement;
B2n = edges target, every event once plus extra draws towards it, 2N draws per epoch; Ccap10 = A with each event's
expected draws per epoch capped at 10 and renormalised to N. Draws per event are constant within each sampling cell
(0.25 GeV 1-5 GeV, 0.5 GeV 5-8 GeV, one cell below 1 and one above 8 GeV), hence the saw-tooth in 5-8 GeV.
Expected values from the 19 Nov train counts; no sampling, no training.
Claim: what the network would be trained on in each sampler trial.""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    style.use()
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
                code_hashes=code_hashes(os.path.abspath(__file__), os.path.abspath(T.__file__)),
                command=" ".join([sys.executable] + sys.argv), inputs={})
    allf = {}
    for horn in ("fhc", "rhc"):
        src = COUNTS.format(horn)
        d = dict(np.load(src))
        prov["inputs"][horn] = dict(counts=src, counts_sha256=sha256_file(src), data_sha256=str(d["data_sha256"]))
        n = T.to_cells(d["n_train"])
        r = schemes(n)
        f = facts(n, r)
        check_against_plan(horn, f)
        allf[horn] = dict(N=float(n.sum()), schemes=f)
    os.makedirs(a.out)
    for horn in ("fhc", "rhc"):
        d = dict(np.load(COUNTS.format(horn)))
        r = schemes(T.to_cells(d["n_train"]))
        for per in ("N", "epoch"):
            fig_spectrum(horn, d["n_train"], r, a.out, per)
    report.write_json(os.path.join(a.out, "summary.json"), allf, sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), prov)
    for horn, v in allf.items():
        print(f"== {horn.upper()} N={v['N']:,.0f}")
        for k, f in v["schemes"].items():
            print(f"  {k:8s} draws {f['draws_over_N']:.2f}N  max/event/epoch {f['max_per_epoch']:7.1f}  used {100*f['used']:3.0f}%"
                  f"  S1 peak/epoch {f['s1_peak_per_epoch']:.2f}  shares {'/'.join(f'{100*s:.0f}' for s in f['shares'])}"
                  f"  target missing {100*f['target_missing']:.0f}%")


if __name__ == "__main__":
    main()
