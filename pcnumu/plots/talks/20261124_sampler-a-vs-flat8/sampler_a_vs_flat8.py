"""Slide figure: FHC expected training draws for one sample under the production samplers A and A-flat8 (no training).

    python -I pcnumu/plots/talks/20261124_sampler-a-vs-flat8/sampler_a_vs_flat8.py --sample {1,2,3} --out OUT

Rates are the library's own (transformer_ee/utils/sampler.rate_table) for each trial's sampler block as resolved from
its spec (r11_sampler-A, r11_sampler-A-flat8), on the frozen FHC train counts (20261119_sampler-target-options/
counts_fhc.npz, the counts the 20 Nov preflight gated on). Before plotting, the sample's 7.5-8 GeV numbers are checked
against the 19 Nov study table (and for S1 the saved preflight, v2/summary_fhc.json). Writes
sampler_a_vs_flat8_fhc_s<k>.{png,pdf,txt} and provenance_s<k>.json into OUT.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "pcnumu", "loop"))
import loop  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402
from transformer_ee.utils import sampler as smp  # noqa: E402

COUNTS = "/data/nova/chow/pcnumu-analysis/studies/20261119_sampler-target-options/counts_fhc.npz"
PREFLIGHT = "/data/nova/chow/pcnumu-analysis/studies/20261120_sampler-preflight/v2/summary_fhc.json"
TRIALS = {"A": "r11_sampler-A", "A-flat8": "r11_sampler-A-flat8"}
STYLE = {"A": style.SERIES[0], "A-flat8": style.SERIES[1]}  # same colours as the preflight drawn-spectrum plot
FINE = np.arange(0, 10.0001, 0.25)  # display bins; counts file has 40 of these plus one >= 10 GeV bin
HI_LO = 7.5
# 19 Nov summary.md, FHC per-bin table, 7.5-8 GeV row: (train events, A rate, A-flat8 rate, decimals as printed)
TABLE_19NOV = {1: (47, 4.28, 965, (2, 0)), 2: (240, 78, 189, (0, 0)), 3: (5188, 11, 8.74, (0, 2))}


def fmt(r):
    return f"{r:.0f}" if r >= 20 else f"{r:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    k, i = a.sample, a.sample - 1
    name = f"sampler_a_vs_flat8_fhc_s{k}"
    if os.path.exists(os.path.join(a.out, f"provenance_s{k}.json")):
        sys.exit(f"refusing to overwrite {a.out}/{name}")

    fine = np.load(COUNTS)["n_train"]  # (3, 41) train events per sample per 0.25 GeV bin
    cf = smp._cells(FINE[:-1])  # pylint: disable=W0212  cell of each display bin
    n = np.zeros((3, smp.NC))
    np.add.at(n.T, smp._cells(0.25 * np.arange(fine.shape[1])), fine.T)  # pylint: disable=W0212
    cfgs = {o: loop.resolve(t)["fhc"]["sampler"] for o, t in TRIALS.items()}
    rates = {o: smp.rate_table(n, c) for o, c in cfgs.items()}
    for o, c in cfgs.items():
        smp.check_rates(n, rates[o], c)

    # ---- verify the 7.5-8 GeV numbers against the saved inputs before labelling
    hc = int(np.flatnonzero(np.isclose(smp.CELL_LO, HI_LO))[0])
    n_hi, r_hi = int(n[i, hc]), {o: float(r[i, hc]) for o, r in rates.items()}
    pre = json.load(open(PREFLIGHT))
    assert pre["trial_samplers"]["r11_sampler-A"] == cfgs["A"]
    assert pre["trial_samplers"]["r11_sampler-A-flat8"] == cfgs["A-flat8"]
    assert np.isclose(rates["A"].max(), pre["trials"]["r11_sampler-A"]["max_rate"], rtol=1e-9)
    assert np.isclose(rates["A-flat8"].max(), pre["trials"]["r11_sampler-A-flat8"]["max_rate"], rtol=1e-9)
    t_n, t_a, t_f, (d_a, d_f) = TABLE_19NOV[k]
    assert n_hi == t_n and round(r_hi["A"], d_a) == t_a and round(r_hi["A-flat8"], d_f) == t_f, (n_hi, r_hi)
    if k == 1:
        pre_cell = [c for c in pre["trials"]["r11_sampler-A-flat8"]["s1_6to8_cells"] if c["cell"] == "7.5-8"][0]
        assert n_hi == pre_cell["n_train"] and np.isclose(r_hi["A-flat8"], pre_cell["rate"], rtol=1e-9)
    print(f"S{k} 7.5-8 GeV: {n_hi} train events; expected draws per event per epoch A {r_hi['A']:.3f}, "
          f"A-flat8 {r_hi['A-flat8']:.3f}")

    # ---- figure
    tag = f"FHC S{k}"
    style.use()
    fig, (ax1, ax2) = style.figure(2, 1, size=(6.0, 4.6))
    for o in TRIALS:
        kw = dict(color=STYLE[o]["color"], ls=STYLE[o]["ls"], lw=2.0, label=o)
        d = fine[i, :40] * rates[o][i, cf] / 0.25
        ax1.stairs(np.where(d > 0, d, np.nan), FINE, **kw)
        ax2.stairs(np.where(fine[i, :40] > 0, rates[o][i, cf], np.nan), FINE, **kw)

    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
    style.labels(ax1, "True energy (GeV)", "Expected draws / GeV")
    style.labels(ax2, "True energy (GeV)", "Expected draws / event")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.16, 0.02), fontsize=11, handlelength=1.8)
    style.tag(ax1, tag, loc="upper right")
    style.tag(ax2, tag, loc="upper left")
    lo2, hi2 = ax2.get_ylim()
    ax2.set_ylim(lo2, hi2 * 3)
    top = max(r_hi, key=r_hi.get)  # higher rate labelled above its bar, lower one below
    for o, r in r_hi.items():
        above = o == top
        ax2.text(7.75 if above else 7.55, r * (1.3 if above else 1 / 1.3), fmt(r), ha="center", va="bottom" if above else "top",
                 fontsize=12, color=STYLE[o]["color"])

    edge = cfgs["A"]["edges"][str(k)]
    frac10 = fine[i, 40] / fine[i].sum()
    caption = f"""
FHC, sample S{k} ({style.SAMPLE_STYLE[str(k)]['label'].split(': ')[1]}), train split (per-sample 76%,
N = {int(n.sum()):,} train events over all samples). Expected draws (target rates from the sampler definition; no
sampling, no training) for the two production samplers, each N draws per epoch with replacement:
A = r11_sampler-A ({json.dumps(cfgs['A'])}: S{k} flat in draws per GeV from 1 to {edge} GeV, per-event rate held
above it) and A-flat8 = r11_sampler-A-flat8 ({json.dumps(cfgs['A-flat8'])}: flat to 8 GeV, each cell drawn in
proportion to its width, split equally among the samples present).
Left: expected training draws per GeV per epoch, in 0.25 GeV bins from 0 to 10 GeV; rates are constant within each
sampling cell (0.25 GeV for 1-5 GeV, 0.5 GeV for 5-8 GeV, <1 GeV and >=8 GeV single cells), so inside a 0.5 GeV cell
the curve keeps the sample's natural slope (saw-tooth). Right: expected draws per original training event per epoch
(log scale). Numbers: the S{k} 7.5-8 GeV cell, {n_hi:,} training events, expected {r_hi['A']:.2f} (A) and
{r_hi['A-flat8']:.2f} (A-flat8) draws per event per epoch (equal to the 19 Nov target-options table). S{k} events at
10 GeV and above ({frac10:.1%} of S{k} train events) are not shown.
Claim: how much each scheme repeats S{k} training events to reach its target spectrum."""
    style.save(fig, a.out, name, caption=caption)
    report.write_json(os.path.join(a.out, f"provenance_s{k}.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__), os.path.join(REPO, "transformer_ee/utils/sampler.py")),
        command=" ".join([sys.executable] + sys.argv),
        inputs=dict(counts=COUNTS, counts_sha256=sha256_file(COUNTS), preflight=PREFLIGHT,
                    preflight_sha256=sha256_file(PREFLIGHT)),
        samplers={TRIALS[o]: c for o, c in cfgs.items()}, sample=k,
        cell_7p5_8=dict(n_train=n_hi, rate_A=r_hi["A"], rate_A_flat8=r_hi["A-flat8"])))
    print(os.path.join(a.out, name + ".png"))


if __name__ == "__main__":
    main()
