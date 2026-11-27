#!/usr/bin/env python
"""Loss curves for every model in the 26 Nov r12 regional comparisons, and the losses at each model's picked epoch.

    python -I pcnumu/studies/20261126_r12-loss-curves/loss_by_model.py OUT_DIR

Per group (r12-lr, r12-flat, the compare.py model sets): loss_<group>.png, one panel per model: training loss and the
run's own checkpoint validation loss (matched validation for samplers, its flattening otherwise) with the picked epoch;
unweighted_<group>.png: the unweighted validation loss (same validation events, no weights; comparable across runs).
losses_at_pick.csv/.md: train, own validation and unweighted validation loss at each model's checkpoint.
r08 logs no valid_full: its own validation loss comes from its epoch lines (4 decimals) and its unweighted curve is
r11_r08-50ep's up to r08's stop (identical runs to there; control_r08 in 20261126_flat-ext-earlystop).
"""
import csv
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from pcnumu.core import data, epochs, style  # noqa: E402
from pcnumu.eval import compare  # noqa: E402

RUNS = compare.RUNS_ROOT
OWN = {"r08": "r08 flattening", "r08-50ep": "r08 flattening", "cosFG-50ep": "r08 flattening",
       "flat-ext": "flat-ext flattening", "flat-ext-ES": "flat-ext flattening"}


def history(trial):
    log = os.path.join(RUNS, trial, "fhc", "train.log")
    ep = {e: (tr, va) for e, tr, va in data.parse_losses(log)[0]}
    rows, _, _ = epochs.parse_log(log)
    vf = {r[0]: (r[1], r[3]) for r in rows}  # epoch -> (checkpoint loss, unweighted)
    return ep, vf


def pick_epoch(trial, sc_dir):
    sc = json.load(open(os.path.join(RUNS, trial, "fhc", sc_dir, "scorecard.json")))
    meta = json.load(open(os.path.join(sc["model_dir"], "checkpoint_metadata.json")))
    return meta.get("pick", {}).get("epoch", meta["best_model"]["epoch"])


def main(out):
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    os.makedirs(out)
    style.use()
    table = []
    for group in ("r12-lr", "r12-flat"):
        models = compare.MODEL_SETS[group]["models"]
        curves = []
        for i, (label, trial, sc_dir) in enumerate(models):
            e_pick = pick_epoch(trial, sc_dir)
            if label == "r08":
                ep, _ = history(trial)
                _, vf = history("r11/r11_r08-50ep")
                n = len(ep)
                own = {e: ep[e][1] for e in ep}
                unw = {e: vf[e][1] for e in range(n)}
            else:
                ep, vf = history(trial)
                if label == "flat-ext-ES":
                    stop = json.load(open(os.path.join(RUNS, trial, "fhc", "derived.json")))["stop_epoch"]
                    ep = {e: v for e, v in ep.items() if e <= stop}
                own = {e: vf[e][0] for e in ep}
                unw = {e: vf[e][1] for e in ep}
            train = {e: ep[e][0] for e in ep}
            curves.append(dict(label=label, st=style.SERIES[i], train=train, own=own, unw=unw, pick=e_pick))
            if not any(r["model"] == label for r in table):
                table.append(dict(model=label, trial=trial, epochs_run=len(train), picked_epoch=e_pick,
                                  train_loss=train[e_pick], own_valid_loss=own[e_pick],
                                  own_valid_weighting=OWN.get(label, "matched (sampler)"),
                                  unweighted_valid_loss=unw[e_pick]))

        fig, grid = style.figure(ncols=3, nrows=2, size=(4.6, 3.6), constrained_layout=True)
        axes = grid.ravel()
        for ax in axes[len(curves):]:
            ax.set_visible(False)
        for k, (ax, c) in enumerate(zip(axes, curves)):
            x = sorted(c["train"])
            ax.plot(x, [c["train"][e] for e in x], color=style.MUTED, ls="--", label="Train")
            ax.plot(x, [c["own"][e] for e in x], color=c["st"]["color"], label="Validation (own weights)")
            ax.axvline(c["pick"], color=c["st"]["color"], lw=1, ls=":")
            style.labels(ax, "Epoch", "Loss" if k % 3 == 0 else None)
            style.tag(ax, f"{c['label']} · pick {c['pick']}", loc="upper right")
        axes[0].legend(loc="center right", fontsize=9)
        style.save(fig, out, f"loss_{group}", caption=(
            f"FHC, {group} models. Per model: training loss (dashed grey, the run's own weighting / sampler draws) and "
            "checkpoint validation loss (solid; matched validation for sampler runs, the run's flattening otherwise) "
            "per epoch; dotted line = checkpoint used in the regional comparison. Losses use different weights, so "
            "compare shapes, not levels, across panels. r08: validation from its epoch lines (4 decimals). "
            "flat-ext-ES: flat-ext up to the replayed stop (epoch 27). One seed."))

        fig, ax = style.figure(size=(7.0, 4.2))
        for c in curves:
            x = sorted(c["unw"])
            ax.plot(x, [c["unw"][e] for e in x], color=c["st"]["color"], ls=c["st"]["ls"], label=c["label"])
            ax.plot([c["pick"]], [c["unw"][c["pick"]]], marker=c["st"]["marker"], color=c["st"]["color"], ms=8)
        style.labels(ax, "Epoch", "Unweighted validation loss")
        style.tag(ax, "FHC · validation set · unweighted")
        ax.legend(loc="upper right", fontsize=10)
        style.save(fig, out, f"unweighted_{group}", caption=(
            f"FHC, {group} models: validation loss with every event weight 1 (valid_full 'unweighted'), same "
            "validation events for all runs, per epoch; marker = checkpoint used in the regional comparison. "
            "This is the one validation loss comparable across runs; it is not what any run optimises or picks on. "
            "r08 = r11_r08-50ep's curve up to its stop at epoch 21 (identical runs there). One seed."))

    keys = list(table[0])
    with open(os.path.join(out, "losses_at_pick.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(out, "losses_at_pick.md"), "w") as f:
        f.write("| Model | Epochs run | Picked epoch | Train | Validation (own weights) | Own weighting | Unweighted validation |\n"
                "|---|---|---|---|---|---|---|\n")
        for r in table:
            f.write(f"| {r['model']} | {r['epochs_run']} | {r['picked_epoch']} | {r['train_loss']:.4f} | "
                    f"{r['own_valid_loss']:.4f} | {r['own_valid_weighting']} | {r['unweighted_valid_loss']:.4f} |\n")
    ver = data.code_version()
    json.dump(dict(script=os.path.abspath(__file__), code=ver, command=" ".join([sys.executable] + sys.argv)),
              open(os.path.join(out, "made_by.json"), "w"), indent=2, default=str)
    print(open(os.path.join(out, "losses_at_pick.md")).read())


if __name__ == "__main__":
    main(sys.argv[1])
