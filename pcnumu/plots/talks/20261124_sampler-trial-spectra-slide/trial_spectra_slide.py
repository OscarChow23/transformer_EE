"""Slide version of the 20 Nov sampler trial spectra: expected training draws per GeV, per sample, for the four r11
sampler trials plus the natural spectrum (no training).

    python -I pcnumu/plots/talks/20261124_sampler-trial-spectra-slide/trial_spectra_slide.py --out OUT

Same quantities as pcnumu/studies/20261120_sampler-trial-spectra/trial_spectra.py (its schemes() and plan checks are
reused), restyled to match the 24 Nov A vs A-flat8 slides: simple axis titles, in-frame "<horn> S<k>" tags, one
compact legend inside the S3 panel, A black / A-flat8 blue as in the preflight plots. Every trial curve is also checked
against the production sampler code (transformer_ee/utils/sampler.rate_table on each trial's resolved sampler block).
Writes trial_spectrum_ (draws per GeV) and trial_draws_per_event_<horn>_per{N,epoch}.{png,pdf,txt} and provenance.json into OUT.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "pcnumu", "loop"))
sys.path.insert(0, os.path.join(REPO, "pcnumu", "studies", "20261120_sampler-trial-spectra"))
sys.path.insert(0, os.path.join(REPO, "pcnumu", "studies", "20261119_sampler-target-options"))
import loop  # noqa: E402
import target_options as T  # noqa: E402
import trial_spectra as TS  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402
from transformer_ee.utils import sampler as smp  # noqa: E402

TRIALS = {"A": "r11_sampler-A", "A-flat8": "r11_sampler-A-flat8", "B2n": "r11_sampler-B2n",
          "Ccap10": "r11_sampler-Ccap10"}
ORDER = ("natural", "A", "A-flat8", "B2n", "Ccap10")
LABELS = {"natural": "Natural (one pass)",
          "A": "A: per-sample edges",
          "A-flat8": "A-flat8: flat to 8 GeV",
          "B2n": "B2n: edges, 2N draws/epoch",
          "Ccap10": "Ccap10: edges, cap 10/event"}
LINE = {"natural": dict(color="0.55", ls="-", lw=1.4),
        "A": dict(color=style.SERIES[0]["color"], ls=style.SERIES[0]["ls"], lw=2.0),
        "A-flat8": dict(color=style.SERIES[1]["color"], ls=style.SERIES[1]["ls"], lw=2.0),
        "B2n": dict(color=style.SERIES[2]["color"], ls=style.SERIES[2]["ls"], lw=1.8),
        "Ccap10": dict(color=style.SERIES[3]["color"], ls=style.SERIES[3]["ls"], lw=1.8)}


def library_rates(n, horn):
    cfgs = {o: loop.resolve(t)["fhc"]["sampler"] for o, t in TRIALS.items()}  # samplers are horn-independent
    return {o: smp.rate_table(n, c) for o, c in cfgs.items()}, cfgs


def fig(horn, nf, r, out, per, kind="gev"):
    n = T.to_cells(nf)
    N = n.sum()
    f, axs = style.figure(3, 1, size=(5.2, 4.4))
    for i, k in enumerate(T.SAMPLES):
        ax = axs[i]
        for o in ORDER:
            v = r[o] * (N / (r[o] * n).sum() if per == "N" else 1.0)
            if kind == "gev":
                d = nf[i, :T.NF - 1] * v[i, T.CF[:T.NF - 1]] / 0.25
            else:
                d = np.where(nf[i, :T.NF - 1] > 0, v[i, T.CF[:T.NF - 1]], 0.0)
            ax.stairs(np.where(d > 0, d, np.nan), T.FINE, label=LABELS[o], **LINE[o])
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (3 if kind == "gev" else 40))
        unit = "GeV" if kind == "gev" else "event"
        style.labels(ax, "True energy (GeV)",
                     (f"Expected draws / {unit} / N draws" if per == "N" else f"Expected draws / {unit} / epoch")
                     if i == 0 else None)
        style.tag(ax, f"{style.HORN[horn]} S{k}", loc="upper right")
    if kind == "gev":
        axs[2].legend(loc="lower right", fontsize=10, handlelength=1.8, labelspacing=0.3)
    else:
        axs[2].legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), fontsize=10, handlelength=1.8, labelspacing=0.3)
    norm = ("per N draws (N = train events = one epoch of A); every scheme scaled to N draws, so B2n is shown at half "
            "its per-epoch value and the curves compare equal compute" if per == "N" else
            "per epoch as trained: N draws for A, A-flat8 and Ccap10, 2N for B2n")
    what = ("Expected training draws per GeV of true energy" if kind == "gev" else
            "Expected draws per original training event (constant within each sampling cell)")
    stem = "trial_spectrum" if kind == "gev" else "trial_draws_per_event"
    style.save(f, out, f"{stem}_{horn}_per{per}", caption=f"""
{style.HORN[horn]} train split (split column), one panel per sample. {what},
{norm}, in 0.25 GeV bins from 0 to 10 GeV (events at 10 GeV and above not shown). The four r11 sampler trials, with
the natural one-pass spectrum (grey) for reference: A = r11_sampler-A, per-sample-edge target (each sample flat from
1 GeV to S1 5 / S2 6 / S3 8 GeV, rate held to 8 GeV, capped under/overflow), N draws with replacement;
A-flat8 = r11_sampler-A-flat8, flat to 8 GeV, N draws with replacement; B2n = r11_sampler-B2n, edges target, every
event once plus extra draws towards it, 2N draws per epoch; Ccap10 = r11_sampler-Ccap10, A with each event's expected
draws per epoch capped at 10 and renormalised to N. Draws per event are constant within each sampling cell (0.25 GeV
1-5 GeV, 0.5 GeV 5-8 GeV, one cell below 1 and one above 8 GeV), hence the saw-tooth in 5-8 GeV in draws per GeV.
Expected values from the 19 Nov train counts, checked against the production sampler code; no sampling, no training.
Same content as studies/20261120_sampler-trial-spectra, restyled for slides.
Claim: what the network would be trained on in each sampler trial.""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    style.use()
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
                code_hashes=code_hashes(os.path.abspath(__file__), os.path.abspath(TS.__file__),
                                        os.path.abspath(T.__file__), os.path.join(REPO, "transformer_ee/utils/sampler.py")),
                command=" ".join([sys.executable] + sys.argv), inputs={})
    work = {}
    for horn in ("fhc", "rhc"):
        src = TS.COUNTS.format(horn)
        d = dict(np.load(src))
        n = T.to_cells(d["n_train"])
        r = TS.schemes(n)
        TS.check_against_plan(horn, TS.facts(n, r))
        lib, cfgs = library_rates(n, horn)
        for o in TRIALS:
            assert np.allclose(r[o], lib[o], rtol=1e-6, atol=0), (horn, o, np.abs(r[o] - lib[o]).max())
        prov["inputs"][horn] = dict(counts=src, counts_sha256=sha256_file(src), data_sha256=str(d["data_sha256"]))
        prov["samplers"] = {TRIALS[o]: c for o, c in cfgs.items()}
        work[horn] = (d["n_train"], r)
    os.makedirs(a.out)
    for horn, (nf, r) in work.items():
        for per in ("N", "epoch"):
            for kind in ("gev", "event"):
                fig(horn, nf, r, a.out, per, kind)
    report.write_json(os.path.join(a.out, "provenance.json"), prov)
    print(a.out)


if __name__ == "__main__":
    main()
