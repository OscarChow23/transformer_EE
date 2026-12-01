#!/usr/bin/env python
"""Test-set physics trajectory across epochs 30-99 for r13_s1none-100ep (FHC).

Directly checks whether S1/S2/S3 regional resolution, shoulder bias, ellipse fraction, and
high-energy feed-down improve, plateau, or overtrain past epoch 50. Reuses pick_epoch.infer
and pcnumu.core.regional.model_metrics (no re-implemented metrics). Refuses to overwrite OUT_DIR.

Usage:
    python -I pcnumu/studies/20261130_r13-comparison/score_100ep_trajectory.py OUT_DIR
"""
import argparse
import csv
import datetime
import glob
import json
import os
import shlex
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, os.path.join(REPO, "pcnumu/eval")]
from pcnumu.core import data, epochs, oscillation as osc, regional as rg, report, style  # noqa: E402
from pcnumu.core.metrics import ellipse_axes, inside_ellipse, relative_error  # noqa: E402
import pick_epoch  # noqa: E402

RUN_DIR = "/data/nova/chow/pcnumu-runs/r13/r13_s1none-100ep/fhc"
EPOCHS = [30, 46, 48, 55, 64, 71, 80, 90, 98, 99]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(out_dir):
        sys.exit(f"Refusing to overwrite {out_dir}")

    (model_dir,) = glob.glob(os.path.join(RUN_DIR, "model_*"))
    cfg = json.load(open(os.path.join(model_dir, "input.json")))
    rows, _, done = epochs.parse_log(os.path.join(RUN_DIR, "train.log"))
    assert done and len(rows) == 100

    # Reference test truth & fingerprint from result.csv
    smp, true, _, ref_fp = data.load_test_predictions(cfg, model_dir)
    axes = ellipse_axes(ref_fp)
    a_pct, b_pct = axes["a_percent"], axes["b_percent"]
    cuts = rg.CUT_SETS["v2"]

    os.makedirs(os.path.join(out_dir, "inferred"))
    # Reuse already-inferred picks if present, else infer on GPU/CPU
    existing = {}
    picks_p = os.path.join(RUN_DIR, "picks", "picks.json")
    if os.path.exists(picks_p):
        pk = json.load(open(picks_p))
        for rule, info in pk["picks"].items():
            cand = os.path.join(RUN_DIR, "picks", f"picked_{rule}", "result.csv")
            if os.path.exists(cand):
                existing[info["epoch"]] = cand

    to_infer = {}
    csv_by_ep = {}
    for e in EPOCHS:
        if e in existing:
            csv_by_ep[e] = existing[e]
        else:
            ckpt = os.path.join(model_dir, f"last_model_epoch_{e:04d}.zip")
            out_csv = os.path.join(out_dir, "inferred", f"result_epoch_{e:04d}.csv")
            to_infer[ckpt] = out_csv
            csv_by_ep[e] = out_csv

    if to_infer:
        print(f"Inferring {len(to_infer)} checkpoints for r13_s1none-100ep...", flush=True)
        pick_epoch.infer(cfg, to_infer)

    # Evaluate regional metrics per sample for each epoch
    hk = rg.wkey(cuts["headline_destination"])
    all_src = rg.wkey(cuts["migration_all"])
    records = []
    for e in EPOCHS:
        # Load predictions via temporary symlink dir or direct load_test_predictions
        pdir = os.path.join(out_dir, f"ep_{e:04d}")
        os.makedirs(pdir)
        os.symlink(csv_by_ep[e], os.path.join(pdir, "result.csv"))
        os.symlink(os.path.join(model_dir, "input.json"), os.path.join(pdir, "input.json"))
        _, _, pred, fp = data.load_test_predictions(cfg, pdir)
        assert fp == ref_fp
        rec = dict(epoch=e, ck_loss=rows[e][1], unw_loss=rows[e][3])
        for s in ("1", "2", "3", "23"):
            sel = np.isin(smp, list(s))
            t, tmu = true["trueE"][sel], true["trueLepE"][sel]
            p, pmu = pred["trueE"][sel], pred["trueLepE"][sel]
            r, rmu = relative_error(p, t), relative_error(pmu, tmu)
            ins = inside_ellipse(100 * r, 100 * rmu, a_pct, b_pct)
            w = dict(unosc=np.ones(t.size), osc=osc.p_mumu(t, osc.ASIMOV_Z, antineutrino=False, matter=True))
            m = rg.model_metrics(t, r, ins, p, cuts, w)
            rec[f"s{s}_res_1_3"] = 100.0 * m["resolution|1-3"]
            rec[f"s{s}_res_3_6"] = 100.0 * m["resolution|3-6"]
            rec[f"s{s}_bias_1_1p5"] = 100.0 * m["bias|1-1.5"]
            rec[f"s{s}_bias_2p5_3"] = 100.0 * m["bias|2.5-3"]
            rec[f"s{s}_ell_1_3"] = 100.0 * m["ellipse_fraction|1-3"]
            rec[f"s{s}_fd4_osc"] = 100.0 * m[rg.vkey("window", "osc", all_src, hk)]
        records.append(rec)

    # Save CSV and Markdown
    with open(os.path.join(out_dir, "trajectory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    hdr = ["Epoch", "Unw val", "S3 res 1-3", "S3 res 3-6", "S3 bias 1-1.5", "S3 bias 2.5-3",
           "S3 FD>=4 osc", "S2 res 1-3", "S1 res 1-3", "S3 ell 1-3"]
    rows_md = [
        [str(r["epoch"]), f"{r['unw_loss']:.5f}", f"{r['s3_res_1_3']:.2f}", f"{r['s3_res_3_6']:.2f}",
         f"{r['s3_bias_1_1p5']:+.2f}", f"{r['s3_bias_2p5_3']:+.2f}", f"{r['s3_fd4_osc']:.2f}",
         f"{r['s2_res_1_3']:.2f}", f"{r['s1_res_1_3']:.2f}", f"{r['s3_ell_1_3']:.2f}"]
        for r in records
    ]
    md = [
        "# `r13_s1none-100ep` Test-Set Trajectory (Epochs 30–99, FHC)",
        "",
        f"Test-set fingerprint `{ref_fp[:12]}`; all values in percent [%] except unweighted val loss. "
        "Single seed (seed 1); no bootstrap error bars shown here.",
        "",
        report.table(hdr, rows_md),
        "",
    ]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))

    # House-style 1x2 plot: resolution 1-3 & 3-6 (left), S3 shoulder biases & FD (right)
    style.use()
    fig, (ax1, ax2) = style.figure(ncols=2, nrows=1, size=(6.4, 4.8))
    xs = [r["epoch"] + 1 for r in records]
    ax1.plot(xs, [r["s3_res_1_3"] for r in records], **style.line("3"), label="S3 1–3 GeV")
    ax1.plot(xs, [r["s2_res_1_3"] for r in records], **style.line("2"), label="S2 1–3 GeV")
    ax1.plot(xs, [r["s1_res_1_3"] for r in records], **style.line("1"), label="S1 1–3 GeV")
    ax1.plot(xs, [r["s3_res_3_6"] for r in records], color=style.SAMPLE_STYLE["3"]["color"],
             ls="--", marker="v", label="S3 3–6 GeV")
    ax1.axvline(50, color=style.MUTED, ls="--", lw=0.9)
    style.labels(ax1, "Epoch (1-based)", "Resolution [%]")
    style.tag(ax1, "FHC · r13_s1none-100ep · test set", loc="upper left")
    ax1.legend(loc="center right", fontsize=9.5)

    ax2.plot(xs, [r["s3_bias_1_1p5"] for r in records], **style.SERIES[1], label="S3 bias 1–1.5 GeV")
    ax2.plot(xs, [r["s3_bias_2p5_3"] for r in records], **style.SERIES[2], label="S3 bias 2.5–3 GeV")
    ax2.axhline(0, color=style.INK, lw=0.8)
    ax2.axvline(50, color=style.MUTED, ls="--", lw=0.9)
    style.labels(ax2, "Epoch (1-based)", "Signed bias [%]")
    style.tag(ax2, "FHC · S3 shoulders · test set", loc="upper left")
    ax2.legend(loc="lower left", fontsize=9.5)

    fig.tight_layout()
    style.save(fig, out_dir, "s1none_100ep_trajectory", caption=(
        "FHC test-set physics trajectory for r13_s1none-100ep (seed 1, epochs 30 to 99; vertical dashed line at "
        "epoch 50). Left: true-energy resolution (q84-q16)/2 for S1/S2/S3 in 1-3 GeV and S3 in 3-6 GeV. "
        "Right: S3 signed median bias in the 1-1.5 and 2.5-3 GeV shoulders. Single seed, no statistical error bars; "
        "claim: tests directly on held-out test events whether training past 50 epochs improves, plateaus, or "
        "overtrains."
    ))
    report.write_json(os.path.join(out_dir, "provenance.json"), dict(
        script=os.path.abspath(__file__), code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__)),
        command=shlex.join([sys.executable, "-I"] + sys.argv),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        test_fingerprint_sha256=ref_fp, epochs=EPOCHS,
    ))


if __name__ == "__main__":
    main()
