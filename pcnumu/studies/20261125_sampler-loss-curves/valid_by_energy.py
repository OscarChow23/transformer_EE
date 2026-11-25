#!/usr/bin/env python
"""Validation loss per true-energy range at every epoch, the four FHC sampler models (no new inference).

    python -I pcnumu/studies/20261125_sampler-loss-curves/valid_by_energy.py \
        --src /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves \
        --out /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-valid-loss-by-energy

One plot per run: the validation loss the trainer logged each epoch, and each true-energy range's contribution to
it. The ranges partition the valid events, so the contributions add up exactly to the logged curve (checked).

Reuses loss_curves.py's per-event validation losses (per_event/<run>.npz: every saved checkpoint, every valid event,
eval mode) with true trueE and the run's expected sampler draws per event per epoch (B2n: 1 baseline + expected extra).
The loss in a range is the weighted mean L = sum w l / sum w over the range's valid events, the same quantity the
trainer logs as the `checkpoint` validation loss, restricted to the range (checked: over all events it equals
train.log's value at every epoch). Ranges of true neutrino energy (GeV, lower edge included): <1, 1-1.5, 1.5-3, 3-5,
5-8, >=8, a partition of the valid events. Weight share = range sum w / all-events sum w; the range's contribution to
the overall validation loss is share x L, and the contributions sum to the overall loss. SE = sqrt(sum w^2 (l - L)^2) / sum w (events independent,
no seed variation); ESS = (sum w)^2 / sum w^2.

Outputs (refuses an existing --out): README.md, valid_loss_by_energy.csv, figures valid_by_energy_<run>.png|pdf|txt,
provenance.json.
"""
import argparse
import csv
import datetime
import json
import os
import socket
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import GIT, code_hashes, code_version, sha256_file  # noqa: E402

R11 = "/data/nova/chow/pcnumu-runs/r11"
RUNS = ["r11_sampler-A", "r11_sampler-A-flat8", "r11_sampler-B2n", "r11_sampler-Ccap10"]
RANGES = [("<1 GeV", 0.0, 1.0), ("1-1.5 GeV", 1.0, 1.5), ("1.5-3 GeV", 1.5, 3.0), ("3-5 GeV", 3.0, 5.0),
          ("5-8 GeV", 5.0, 8.0), (">=8 GeV", 8.0, np.inf)]
# six distinct house colours (SERIES and the sample palette), with distinct markers and line styles
COLORS = [style.SERIES[1]["color"], style.SERIES[2]["color"], style.SERIES[3]["color"], style.SERIES[4]["color"],
          style.SAMPLE_STYLE["2"]["color"], style.MUTED]
MARKERS = ["s", "^", "v", "D", "o", "P"]
LSTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
TOL = 1e-6


def label(lo, hi):
    e = r"E_\nu^{\rm true}"
    if lo == 0:
        return rf"${e} < {hi:g}$ GeV"
    return rf"${lo:g} \leq {e} < {hi:g}$ GeV" if np.isfinite(hi) else rf"${e} \geq {lo:g}$ GeV"


def wstats(l, w):
    sw = w.sum()
    L = (l * w).sum(1) / sw
    return L, np.sqrt(((w ** 2) * (l - L[:, None]) ** 2).sum(1)) / sw, float(sw), float(sw ** 2 / (w ** 2).sum())


def fig_run(out, name, short, ep, res, logged, sel, n_valid):
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    from matplotlib.ticker import MaxNLocator  # pylint: disable=C0415
    fig, ax = style.figure(size=(7.6, 5.4))
    ax.plot(ep, logged, color=style.INK, lw=2.2, marker="o", ms=3,
            label="Validation loss, all energies (as logged in training)")
    for k, (rn, lo, hi) in enumerate(RANGES):
        x = res[rn]
        c = x["share"] * x["L"]
        sc = x["share"] * x["se"]
        ax.fill_between(ep, c - sc, c + sc, color=COLORS[k], alpha=0.2, lw=0)
        ax.plot(ep, c, color=COLORS[k], ls=LSTYLES[k], marker=MARKERS[k], ms=3,
                label=f"{label(lo, hi)}: N={x['n']}, weight share {x['share']:.3f}")
    ax.axvline(sel, color=style.INK, ls=":", lw=1.1, label=f"Selected checkpoint (epoch {sel})")
    ax.set_ylim(0, 1.15 * max(float(np.max(logged)), ax.get_ylim()[1]))  # room for the tag
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.5, ep[-1] + 0.5)
    style.labels(ax, "Epoch", "Contribution to validation loss")
    style.tag(ax, f"FHC · sampler {short} · validation", loc="upper right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.36)
    cap = (f"{name} (FHC), validation split ({n_valid} events), every saved checkpoint (epochs 0-{ep[-1]}). Black: "
           f"the validation loss printed in train.log each epoch (the matched `checkpoint` loss used to select the "
           f"checkpoint). Coloured: each true neutrino energy range's contribution to it, weight share x weighted mean "
           f"per-event loss (0.5 MAPE trueE + 0.5 MAPE trueLepE) of the range's events, weights = the run's expected "
           f"sampler draws per event per epoch. The ranges cover every valid event once, so the coloured curves add "
           f"up to the black one at every epoch (checked; per-event losses recomputed from each saved checkpoint "
           f"afterwards with dropout off reproduce the logged values). Bands: statistical SE (events independent, no "
           f"training-seed variation). Legend: valid events and weight share per range; a small share means a range "
           f"moves the total little even if its own loss changes a lot. Dotted line: selected checkpoint (lowest "
           f"5-epoch centred moving average). Weights differ per trial: compare within a trial, not across trials or "
           f"with r08.")
    style.save(fig, out, f"valid_by_energy_{short}", caption=cap)
    plt.close("all")


def main():  # pylint: disable=R0914
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--allow-dev", action="store_true", help="development only: accept a development-subset source")
    a = ap.parse_args()
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    if os.path.exists(os.path.join(src, "INCOMPLETE")) or not os.path.isfile(os.path.join(src, "provenance.json")):
        sys.exit("source study is incomplete")
    sprov = json.load(open(os.path.join(src, "provenance.json")))
    ssum = json.load(open(os.path.join(src, "summary.json")))
    if not a.allow_dev and (sprov.get("development_subset") or a.runs != RUNS or not (
            ssum["checks"]["logged_reproduced_within_tol"] and ssum["checks"]["prior_reproduced_within_tol"])):
        sys.exit("source study is a development subset or failed its reproduction checks")
    os.makedirs(out, exist_ok=False)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    version = code_version()
    git = GIT if os.path.exists(GIT) else "git"
    status = subprocess.run([git, "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout
    table = list(csv.DictReader(open(os.path.join(src, "per_epoch_losses.csv"))))
    style.use()

    rows, inputs, worst, md_rows = [], {}, {"vs_source_table": 0.0, "vs_train_log": 0.0}, []
    for name in a.runs:
        short = name.replace("r11_sampler-", "")
        rel = f"per_event/{short}.npz"
        p = os.path.join(src, rel)
        h = sha256_file(p)
        if sprov["outputs"].get(rel) != h:
            sys.exit(f"{rel}: sha256 differs from the source provenance")
        inputs[rel] = dict(path=p, sha256=h)
        pk = os.path.join(R11, name, "fhc", "picks", "picks.json")
        inputs[f"{name}/picks.json"] = dict(path=pk, sha256=sha256_file(pk))
        sel = json.load(open(pk))["picks"]["smoothed"]["epoch"]
        z = np.load(p)
        ep = z["epochs"]
        if sel not in ep:  # development subsets only
            sel = int(ep[-1])
        lv, wv, yv = z["valid"].astype(np.float64), z["valid_rate"], z["valid_trueE"]
        Lall, seall, swall, _ = wstats(lv, wv)
        ref = {int(x["epoch"]): x for x in table if x["run"] == name}
        for i, e in enumerate(ep):
            worst["vs_source_table"] = max(worst["vs_source_table"], abs(Lall[i] / float(ref[int(e)]["fixed_valid"]) - 1))
            worst["vs_train_log"] = max(worst["vs_train_log"],
                                        abs(Lall[i] / float(ref[int(e)]["logged_valid_checkpoint"]) - 1))
        if (yv < 0).any():
            sys.exit("negative true energy")
        res = {}
        for rn, lo, hi in RANGES:
            m = (yv >= lo) & (yv < hi)
            L, se, sw, ess = wstats(lv[:, m], wv[m])
            res[rn] = dict(L=L, se=se, n=int(m.sum()), share=sw / swall, ess=ess)
            for i, e in enumerate(ep):
                rows.append(dict(run=name, epoch=int(e), selected=bool(e == sel), range=rn, e_lo=lo,
                                 e_hi=None if np.isinf(hi) else hi, n_valid=int(m.sum()), sumw_valid=sw,
                                 weight_share=sw / swall, ess_valid=ess, L_valid=float(L[i]), se_valid=float(se[i]),
                                 contribution_to_overall=float(sw / swall * L[i]), overall_valid=float(Lall[i]),
                                 overall_valid_se=float(seall[i]),
                                 logged_valid_checkpoint=float(ref[int(e)]["logged_valid_checkpoint"])))
            imin = int(np.argmin(L))
            isel = list(ep).index(sel)
            md_rows.append([short, rn, res[rn]["n"], f"{res[rn]['share']:.3f}", f"{res[rn]['ess']:.0f}", sel,
                            f"{L[isel]:.4f} ± {se[isel]:.4f}", int(ep[imin]), f"{L[imin]:.4f}",
                            f"{L[-1]:.4f} ± {se[-1]:.4f}", f"{L[-1] - L[isel]:+.4f}",
                            f"{res[rn]['share'] * (L[-1] - L[isel]):+.4f}", f"{Lall[-1] - Lall[isel]:+.4f}"])
        tot = sum(res[rn]["share"] * res[rn]["L"] for rn, _, _ in RANGES)
        if not np.allclose(tot, Lall, rtol=1e-10, atol=0) or abs(sum(res[rn]["share"] for rn, _, _ in RANGES) - 1) > 1e-12 \
                or sum(res[rn]["n"] for rn, _, _ in RANGES) != len(yv):
            sys.exit(f"{name}: ranges do not partition the valid events or contributions do not add up")
        logged = np.array([float(ref[int(e)]["logged_valid_checkpoint"]) for e in ep])
        fig_run(out, name, short, ep, res, logged, sel, len(yv))

    if not a.allow_dev and max(worst.values()) > TOL:
        sys.exit(f"overall validation loss does not reproduce: {worst}")
    with open(os.path.join(out, "valid_loss_by_energy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Validation loss by true-energy range, every epoch, FHC balanced-sampler models (r11)", "",
          f"Made by `pcnumu/studies/20261125_sampler-loss-curves/valid_by_energy.py` at commit `{version['commit']}` "
          f"(tracked files dirty: {version['dirty']}) from the per-event losses of `{src}` (no new inference).", "",
          "**DEVELOPMENT SOURCE: numbers are not valid.**" if a.allow_dev else "", "",
          "## Method", "", "```", __doc__.split("Outputs (")[0].strip(), "```", "",
          f"Overall validation loss (all events) vs train.log's logged checkpoint loss, max |rel. diff| over all "
          f"epochs and runs: {worst['vs_train_log']:.1e}; vs the source table: {worst['vs_source_table']:.1e}.", "",
          "## Per range: selected checkpoint vs last epoch", "",
          report.table(["run", "range", "valid N", "weight share", "ESS", "selected", "loss at selected ± SE",
                        "min epoch", "min loss", "loss at last ± SE", "change sel→last",
                        "contribution sel→last (share × change)", "overall change sel→last"], md_rows), "",
          "Single epochs in sparse ranges are noisy; read trends, not single points. The ranges partition the "
          "valid events: contributions add up to the overall loss and the change column adds up to the overall "
          "change.", "",
          "Figures: " + ", ".join(f"`valid_by_energy_{n.replace('r11_sampler-', '')}.png`" for n in a.runs), ""]
    open(os.path.join(out, "README.md"), "w").write("\n".join(md))
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO),
                command=" ".join([sys.executable, "-I", os.path.relpath(os.path.abspath(sys.argv[0]), REPO)] +
                                 sys.argv[1:]),
                cwd=os.getcwd(), code=version, git_status_porcelain=status, code_hashes=code_hashes(__file__),
                started=started, finished=datetime.datetime.now().isoformat(timespec="seconds"),
                host=socket.gethostname(), source_study=src,
                source_provenance_sha256=sha256_file(os.path.join(src, "provenance.json")), inputs=inputs,
                checks=worst, ranges=[[r, lo, None if np.isinf(hi) else hi] for r, lo, hi in RANGES])
    prov["outputs"] = {f: sha256_file(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    report.write_json(os.path.join(out, "provenance.json"), prov)
    print("done:", out)


if __name__ == "__main__":
    main()
