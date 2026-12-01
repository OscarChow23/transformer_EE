#!/usr/bin/env python
"""Loss-curve and overtraining diagnostics for the r13 FHC batch alongside r11/r12 controls.

Reads only train.log (valid_full and epoch lines; CPU-only, no inference). Writes into OUT_DIR
(refuses to overwrite):
  r13_overtraining_and_cyclic.{png,pdf,txt}   100-epoch s1none overtraining check + cyclic LR vs s1none seeds
  r13_seed_curves.{png,pdf,txt}               seed-to-seed loss trajectories for s1none (1-3) and P25-a0.5 (1-3)
  summary.md                                  per-run pick epochs, unweighted minima, and 100-epoch trajectory table
  provenance.json                             script, commit, command, input train.log sha256s

Usage:
    python -I pcnumu/studies/20261130_r13-loss-curves/plot_r13_losses.py OUT_DIR
"""
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from pcnumu.core import data, epochs, report, style  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
LR_LINE = re.compile(r"^Epoch: (\d+), lr for next update: (\S+)\s*$")

RUNS = [
    # (label, rel_path, draws_per_epoch_over_N, family)
    ("r11_r08-50ep", "r11/r11_r08-50ep", 1, "control"),
    ("r12_flat-ext", "r12/r12_flat-ext", 1, "control"),
    ("r12_flat-ext-s1none (s1)", "r12/r12_flat-ext-s1none", 1, "s1none"),
    ("r13_s1none-seed2 (s2)", "r13/r13_s1none-seed2", 1, "s1none"),
    ("r13_s1none-seed3 (s3)", "r13/r13_s1none-seed3", 1, "s1none"),
    ("r13_s1none-100ep (s1)", "r13/r13_s1none-100ep", 1, "s1none-100ep"),
    ("r13_s1none-lin-P50-a0.5", "r13/r13_s1none-lin-P50-a0.5", 1, "s1none-lr"),
    ("r11_sampler-B2n", "r11/r11_sampler-B2n", 2, "b2n-ctrl"),
    ("r12_b2n-lin-P25-a0.5 (s1)", "r12/r12_b2n-lin-P25-a0.5", 2, "p25"),
    ("r13_b2n-lin-P25-a0.5-seed2 (s2)", "r13/r13_b2n-lin-P25-a0.5-seed2", 2, "p25"),
    ("r13_b2n-lin-P25-a0.5-seed3 (s3)", "r13/r13_b2n-lin-P25-a0.5-seed3", 2, "p25"),
]


def parse_extras(log_path):
    """Last-session train_loss and logged next-epoch LR by epoch."""
    tr, lr = {}, {}
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("Start Time:"):
                tr, lr = {}, {}
            elif (m := epochs.EPOCH_LINE.match(line)):
                tr[int(m.group(1))] = float(m.group(2))
            elif (m := LR_LINE.match(line)):
                lr[int(m.group(1))] = float(m.group(2))
    return tr, lr


def load_all():
    loaded = {}
    hashes = {}
    for label, rel, k, fam in RUNS:
        log_path = os.path.join(RUNS_ROOT, rel, "fhc", "train.log")
        hashes[log_path] = data.sha256_file(log_path)
        rows, ep_lines, done = epochs.parse_log(log_path)
        tr, lr = parse_extras(log_path)
        n_ep = len(rows)
        p = epochs.picks(rows, ep_lines, n_ep)
        unw = [r[3] for r in rows]
        wb = [r[2] for r in rows]
        ck = [r[1] for r in rows]
        unw_min_ep = epochs.first_min(unw)
        unw_sm_ep, unw_sm_val = epochs.smoothed(unw)
        loaded[rel] = dict(
            label=label, rel=rel, k=k, family=fam, n_ep=n_ep, done=done,
            ep=[r[0] for r in rows], ck=ck, wb=wb, unw=unw, tr=tr, lr=lr,
            picks=p, unw_min_ep=unw_min_ep, unw_min=unw[unw_min_ep],
            unw_sm_ep=unw_sm_ep, unw_sm=unw_sm_val,
        )
    return loaded, hashes


def plot_overtraining_and_cyclic(loaded, out_dir):
    fig, (ax1, ax2) = style.figure(ncols=2, nrows=1, size=(6.4, 4.8))

    # Left panel: r13_s1none-100ep vs r12_flat-ext-s1none (seed 1)
    r100 = loaded["r13/r13_s1none-100ep"]
    r50 = loaded["r12/r12_flat-ext-s1none"]
    ep100 = [e + 1 for e in r100["ep"]]
    ep50 = [e + 1 for e in r50["ep"]]
    tr100 = [r100["tr"][e] for e in r100["ep"]]

    ax1.plot(ep100, r100["ck"], color=style.MUTED, lw=1.2, alpha=0.55, label="s1none-100ep weighted valid")
    ax1.plot(ep100, tr100, **{**style.SERIES[1], "ms": 2.5}, label="s1none-100ep train (weighted)")
    ax1.plot(ep100, r100["unw"], **{**style.SERIES[2], "ms": 2.5}, label="s1none-100ep unweighted valid")
    ax1.plot(ep50, r50["unw"], **{**style.SERIES[0], "ms": 2.5, "ls": ":"}, label="r12 s1none (50 ep) unw. valid")
    ax1.axvline(50, color=style.MUTED, lw=0.9, ls="--")
    ax1.axvline(r100["unw_min_ep"] + 1, color=style.SERIES[2]["color"], lw=0.9, alpha=0.6)
    ax1.set_ylim(0.068, 0.115)
    ax1.set_xlim(0, 102)
    style.labels(ax1, "Epoch (1-based)", "Loss")
    style.tag(ax1, "FHC · s1none 100 ep vs 50 ep", loc="upper left")
    ax1.legend(loc="upper right", fontsize=9.5)

    # Right panel: r13_s1none-lin-P50-a0.5 vs s1none seeds 1-3 (unweighted valid)
    cyc = loaded["r13/r13_s1none-lin-P50-a0.5"]
    s1 = loaded["r12/r12_flat-ext-s1none"]
    s2 = loaded["r13/r13_s1none-seed2"]
    s3 = loaded["r13/r13_s1none-seed3"]
    for idx, (rec, name) in enumerate([
        (s1, "s1none seed 1 (const LR)"),
        (s2, "s1none seed 2 (const LR)"),
        (s3, "s1none seed 3 (const LR)"),
        (cyc, "s1none-lin-P50-a0.5 (1-cycle LR)"),
    ]):
        x = [e + 1 for e in rec["ep"]]
        ax2.plot(x, rec["unw"], **{**style.SERIES[idx], "ms": 3.0}, label=name)
    ax2.set_ylim(0.072, 0.105)
    ax2.set_xlim(0, 52)
    style.labels(ax2, "Epoch (1-based)", "Unweighted validation loss")
    style.tag(ax2, "FHC · cyclic LR vs s1none seeds", loc="upper left")
    ax2.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout()
    u49 = r100["unw"][49]
    u99 = r100["unw"][99]
    umin = r100["unw_min"]
    umin_ep = r100["unw_min_ep"]
    caption = (
        "Left: training loss (weighted, dropout on), weighted checkpoint validation loss, and unweighted validation "
        "loss (all 114,114 FHC validation events at weight 1) over 100 epochs for r13_s1none-100ep alongside "
        "r12_flat-ext-s1none (seed 1, 50 epochs); vertical dashed line marks epoch 50 and red line marks the "
        f"unweighted minimum (epoch {umin_ep}, {umin:.4f}; epoch 49 = {u49:.4f}, epoch 99 = {u99:.4f}). "
        "Right: unweighted validation loss over 50 epochs for r13_s1none-lin-P50-a0.5 (one linear-cosine LR cycle, "
        "a=0.5) compared with the three constant-LR s1none seeds (r12 seed 1, r13 seeds 2-3). "
        "Single run per curve; no statistical error bars; read directly from train.log valid_full lines. "
        "Claim: compares whether s1none keeps improving or begins overtraining past epoch 50, and whether "
        "one-cycle cosine LR lowers unweighted validation loss beyond s1none's 3-seed spread."
    )
    style.save(fig, out_dir, "r13_overtraining_and_cyclic", caption=caption)


def plot_seed_curves(loaded, out_dir):
    fig, (ax1, ax2) = style.figure(ncols=2, nrows=1, size=(6.4, 4.8))

    # Left panel: s1none seeds 1-3 (unweighted valid + smoothed pick marker)
    for idx, (rel, name) in enumerate([
        ("r12/r12_flat-ext-s1none", "s1none seed 1"),
        ("r13/r13_s1none-seed2", "s1none seed 2"),
        ("r13/r13_s1none-seed3", "s1none seed 3"),
        ("r11/r11_r08-50ep", "r08-50ep (control)"),
    ]):
        rec = loaded[rel]
        x = [e + 1 for e in rec["ep"]]
        st = {**style.SERIES[idx], "ms": 2.8}
        ax1.plot(x, rec["unw"], **st, label=f"{name} (sm ep {rec['picks']['smoothed']})")
        sm = rec["picks"]["smoothed"]
        ax1.scatter([sm + 1], [rec["unw"][sm]], color=st["color"], s=55, zorder=5, edgecolors=style.INK, lw=0.8)
    ax1.set_ylim(0.072, 0.105)
    ax1.set_xlim(0, 52)
    style.labels(ax1, "Epoch (1-based)", "Unweighted validation loss")
    style.tag(ax1, "FHC · s1none seeds 1-3", loc="upper left")
    ax1.legend(loc="upper right", fontsize=9.5)

    # Right panel: P25-a0.5 seeds 1-3 + B2n control (unweighted valid + replay_r08 marker)
    for idx, (rel, name) in enumerate([
        ("r12/r12_b2n-lin-P25-a0.5", "P25-a0.5 seed 1"),
        ("r13/r13_b2n-lin-P25-a0.5-seed2", "P25-a0.5 seed 2"),
        ("r13/r13_b2n-lin-P25-a0.5-seed3", "P25-a0.5 seed 3"),
        ("r11/r11_sampler-B2n", "B2n const LR (control)"),
    ]):
        rec = loaded[rel]
        x = [2 * (e + 1) for e in rec["ep"]]  # exposure = 2N per B2n epoch
        st = {**style.SERIES[idx], "ms": 3.0}
        rp = rec["picks"]["replay_r08"]
        ax2.plot(x, rec["unw"], **st, label=f"{name} (r08-rep ep {rp})")
        ax2.scatter([2 * (rp + 1)], [rec["unw"][rp]], color=st["color"], s=55, zorder=5, edgecolors=style.INK, lw=0.8)
    ax2.set_ylim(0.072, 0.105)
    ax2.set_xlim(0, 52)
    style.labels(ax2, "Training exposure (events drawn / N)", "Unweighted validation loss")
    style.tag(ax2, "FHC · P25-a0.5 seeds 1-3 + B2n", loc="upper left")
    ax2.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout()
    caption = (
        "Unweighted FHC validation loss (114,114 events, weight 1) across seeds 1-3. "
        "Left: s1none seeds 1-3 (r12 seed 1, r13 seeds 2-3) and r11_r08-50ep control; circled points mark each "
        "run's smoothed checkpoint-loss pick. "
        "Right: B2n + linear-cosine LR P25-a0.5 seeds 1-3 (r12 seed 1, r13 seeds 2-3) and constant-LR r11_sampler-B2n, "
        "plotted against training exposure (2N events drawn per B2n epoch); circled points mark each run's "
        "pre-registered replay_r08 pick (r08 early stopping replayed on r08-weighted validation). "
        "Read from train.log valid_full lines; sampler caveats apply (matched validation, fixed epochs, no early stop). "
        "Claim: shows seed-to-seed loss consistency and pick-epoch stability for both leading families."
    )
    style.save(fig, out_dir, "r13_seed_curves", caption=caption)


def write_summary(loaded, out_dir):
    lines = [
        "# R13 Loss-Curve & Overtraining Diagnostics (FHC, train.log)",
        "",
        "Zero-based epochs (`train.log` convention). Unweighted validation = all 114,114 FHC validation events at weight 1.",
        "",
        "## Pick epochs & unweighted validation minima",
        "",
        "| Run | Epochs | raw ep | smoothed ep | replay_r08 ep (stop) | unw min ep | unw min loss | last ep unw loss |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for _, rel, _, _ in RUNS:
        r = loaded[rel]
        p = r["picks"]
        rp = f"{p['replay_r08']} ({p['replay_stop_epoch']})" if p["replay_r08"] is not None else "—"
        lines.append(
            f"| `{rel}` | {r['n_ep']} | {p['raw']} | {p['smoothed']} | {rp} | "
            f"{r['unw_min_ep']} | {r['unw_min']:.5f} | {r['unw'][-1]:.5f} |"
        )

    # 100-epoch trajectory & seed-1 agreement check
    r100 = loaded["r13/r13_s1none-100ep"]
    r50 = loaded["r12/r12_flat-ext-s1none"]
    diffs_unw = [abs(r100["unw"][e] - r50["unw"][e]) for e in range(50)]
    diffs_ck = [abs(r100["ck"][e] - r50["ck"][e]) for e in range(50)]
    lines += [
        "",
        "## `r13_s1none-100ep` overtraining check",
        "",
        f"- Epochs 0–49 vs `r12_flat-ext-s1none` (both seed 1): max |Δ unweighted valid| = `{max(diffs_unw):.2e}`, "
        f"max |Δ weighted valid| = `{max(diffs_ck):.2e}`.",
        f"- Lowest unweighted valid loss: epoch **{r100['unw_min_ep']}** (`{r100['unw_min']:.5f}`); "
        f"smoothed unweighted min: epoch **{r100['unw_sm_ep']}** (`{r100['unw_sm']:.5f}`).",
        f"- Lowest weighted valid loss (`raw`): epoch **{r100['picks']['raw']}** (`{r100['ck'][r100['picks']['raw']]:.5f}`); "
        f"`smoothed`: epoch **{r100['picks']['smoothed']}** (`{r100['picks']['smoothed_value']:.5f}`).",
        "",
        "| Epoch (0-based) | Train loss (weighted) | Weighted valid | Unweighted valid | Δ unw vs ep 49 |",
        "|---:|---:|---:|---:|---:|",
    ]
    base49 = r100["unw"][49]
    for e in [9, 19, 29, 39, 48, 49, 59, 69, 79, 89, 99]:
        if e < r100["n_ep"]:
            lines.append(
                f"| {e} | {r100['tr'][e]:.5f} | {r100['ck'][e]:.5f} | {r100['unw'][e]:.5f} | "
                f"{r100['unw'][e] - base49:+.5f} |"
            )

    # Cyclic LR summary
    cyc = loaded["r13/r13_s1none-lin-P50-a0.5"]
    lrs = [cyc["lr"][e] for e in sorted(cyc["lr"])]
    lines += [
        "",
        "## `r13_s1none-lin-P50-a0.5` LR schedule check",
        "",
        f"- Logged LR after epoch 0: `{cyc['lr'].get(0):.4e}`, epoch 1: `{cyc['lr'].get(1):.4e}`, "
        f"min: `{min(lrs):.4e}`, max: `{max(lrs):.4e}`.",
        f"- Unweighted valid min: epoch **{cyc['unw_min_ep']}** (`{cyc['unw_min']:.5f}`) vs s1none seeds 1–3 minima: "
        f"`{r50['unw_min']:.5f}` (s1), `{loaded['r13/r13_s1none-seed2']['unw_min']:.5f}` (s2), "
        f"`{loaded['r13/r13_s1none-seed3']['unw_min']:.5f}` (s3).",
        "",
    ]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main(out_dir):
    out_dir = os.path.abspath(out_dir)
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists; refusing to overwrite")
    os.makedirs(out_dir)
    style.use()
    loaded, hashes = load_all()
    plot_overtraining_and_cyclic(loaded, out_dir)
    plot_seed_curves(loaded, out_dir)
    write_summary(loaded, out_dir)
    report.write_json(os.path.join(out_dir, "provenance.json"), dict(
        script=os.path.abspath(__file__),
        code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__)),
        command=" ".join([sys.executable] + sys.argv),
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        inputs_sha256=hashes,
    ))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: plot_r13_losses.py OUT_DIR")
    main(sys.argv[1])
