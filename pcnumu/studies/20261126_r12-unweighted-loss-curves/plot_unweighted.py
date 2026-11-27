"""Training loss with the unweighted validation loss on top, per run, for the finished r12 runs and their controls
(Oscar, 26 Nov; 27 Nov: all eight runs finished, s1none and P12.5-a0.9 added). The weighted checkpoint loss is drawn faintly for reference.

x = training exposure in events drawn / N (N = train rows): epoch e is e+1 for constant-LR runs (every event once)
and 2(e+1) for B2n runs (2N draws per epoch), so the two families line up by exposure.

Usage: python -I pcnumu/studies/20261126_r12-unweighted-loss-curves/plot_unweighted.py OUT_DIR   (refuses to overwrite)
"""
import hashlib
import json
import os
import subprocess
import sys
import time

CODE = "/data/nova/chow/transformerEE-pcnumu-loop"
sys.path.insert(0, CODE)
from pcnumu.core import style  # noqa: E402
from pcnumu.core.epochs import EPOCH_LINE, parse_log  # noqa: E402

R = "/data/nova/chow/pcnumu-runs"
RUNS = [  # (label, run dir, draws per epoch / N)
    ("r11_r08-50ep (control)", f"{R}/r11/r11_r08-50ep/fhc", 1),
    ("r12_flat-ext", f"{R}/r12/r12_flat-ext/fhc", 1),
    ("r12_flat-ext-s1none", f"{R}/r12/r12_flat-ext-s1none/fhc", 1),
    ("r11_sampler-B2n (control)", f"{R}/r11/r11_sampler-B2n/fhc", 2),
    ("r12_b2n-lin-P12.5-a0.5", f"{R}/r12/r12_b2n-lin-P12.5-a0.5/fhc", 2),
    ("r12_b2n-lin-P12.5-a0.9", f"{R}/r12/r12_b2n-lin-P12.5-a0.9/fhc", 2),
    ("r12_b2n-lin-P6.25-a0.5", f"{R}/r12/r12_b2n-lin-P6.25-a0.5/fhc", 2),
    ("r12_b2n-lin-P25-a0.5", f"{R}/r12/r12_b2n-lin-P25-a0.5/fhc", 2),
]
YLIM = (0.070, 0.130)


def train_losses(log):
    """{epoch: train_loss} from the last session of train.log."""
    out = {}
    for line in open(log, errors="replace"):
        if line.startswith("Start Time:"):
            out = {}
        elif (m := EPOCH_LINE.match(line)):
            out[int(m.group(1))] = float(m.group(2))
    return out


def main(out):
    if os.path.exists(out):
        sys.exit(f"{out} exists; refusing to overwrite")
    style.use()
    fig, axes = style.figure(ncols=2, nrows=4, size=(5.2, 3.4), sharex=True, sharey=True)
    hashes, notes = {}, []
    for ax, (label, d, k) in zip(axes.flat, RUNS):
        log = os.path.join(d, "train.log")
        hashes[log] = hashlib.sha256(open(log, "rb").read()).hexdigest()
        rows, _, done = parse_log(log)
        tr = train_losses(log)
        ep = [r[0] for r in rows]
        x = [k * (e + 1) for e in ep]
        unw = [r[3] for r in rows]
        ax.plot(x, [r[1] for r in rows], color=style.MUTED, alpha=0.45, lw=1.2, label="validation, weighted (checkpoint)")
        ax.plot([k * (e + 1) for e in sorted(tr)], [tr[e] for e in sorted(tr)], **{**style.SERIES[1], "ms": 3},
                label="training")
        ax.plot(x, unw, **{**style.SERIES[2], "ms": 3}, label="validation, unweighted")
        best = ep[unw.index(min(unw))]
        ax.axvline(k * (best + 1), color=style.SERIES[2]["color"], lw=0.8, alpha=0.5)
        ax.set_ylim(*YLIM)
        status = "" if done else f" (running: {len(ep)} epochs)"
        style.tag(ax, label + status)
        notes.append(f"{label}: {len(ep)} epochs, lowest unweighted validation loss at epoch {best} "
                     f"({min(unw):.4f}){status}")
    for ax in axes[-1]:
        style.labels(ax, "Training exposure (events drawn / N)", None)
    for ax in axes[:, 0]:
        style.labels(ax, None, "Loss")
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    commit = subprocess.run(["git", "-C", CODE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", CODE, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    style.save(fig, out, "train_vs_unweighted_valid", caption=(
        "Loss per epoch for the finished r12 FHC runs and their controls (seed 1, one run each). Blue: training loss as "
        "logged by the trainer (mean over the epoch's batches, dropout on); for r11_r08-50ep and r12_flat-ext it is "
        "weighted by the run's own flattening weights, for the B2n runs it is over the sampler's draws (weight 1), so it "
        "is NOT on the same event population as the unweighted validation loss and the gap between them is not by "
        "itself overfitting (like-for-like gap: studies/20261125_sampler-train-valid-gap). Red: validation loss with "
        "every one of the 114,114 FHC validation events weighted 1; vertical red line at its lowest epoch. Grey: the "
        "weighted validation loss each run's checkpoint pick uses (r08 weights, flat-ext weights, or B2n matched "
        "weights); its values are not comparable across runs. x: events drawn / N (constant-LR epoch = 1, B2n epoch = "
        "2). y clipped to 0.070-0.130: the first training point (0.139-0.169) is off scale. Read from train.log "
        "valid_full lines; no statistical uncertainty shown; single seed, so run-to-run spread is not included. "
        "Claim: unweighted validation loss falls through the whole run in every run, so it never signals a stop; "
        "the B2n runs' weighted curve flattens from about epoch 4 while the unweighted one keeps falling."))
    json.dump(dict(script=os.path.abspath(__file__), commit=commit, dirty=dirty, script_tracked=False,
                   command=" ".join(sys.argv), time=time.strftime("%Y-%m-%d %H:%M:%S"), inputs_sha256=hashes,
                   notes=notes), open(os.path.join(out, "provenance.json"), "w"), indent=1)
    print("\n".join(notes))


if __name__ == "__main__":
    main(sys.argv[1])
