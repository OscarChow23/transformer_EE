#!/usr/bin/env python
"""Tasks 2 & 4: Score fixed natural-spectrum picks across all 5 runs via pick_epoch.py,
and compare B2n test-set resolution & energy-scale bias at epochs 4, 8, 22 (natural pick), and 24
by sample and true-energy bin (especially S2/S3 5-8 GeV).

Does not modify any existing run outputs or RUN_DIR/picks directories.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import polars as pl

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import data, metrics as met, report, style  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "pcnumu/eval"))
import pick_epoch  # noqa: E402

RUNS_ROOT = "/data/nova/chow/pcnumu-runs"
RUNS = [
    ("r11_sampler-B2n", f"{RUNS_ROOT}/r11/r11_sampler-B2n/fhc"),
    ("r11_sampler-A", f"{RUNS_ROOT}/r11/r11_sampler-A/fhc"),
    ("r11_sampler-A-flat8", f"{RUNS_ROOT}/r11/r11_sampler-A-flat8/fhc"),
    ("r11_sampler-Ccap10", f"{RUNS_ROOT}/r11/r11_sampler-Ccap10/fhc"),
    ("r11_r08-50ep", f"{RUNS_ROOT}/r11/r11_r08-50ep/fhc"),
]
R08_REF = f"{RUNS_ROOT}/r08_per-sample-flat/fhc"

E_BINS = [
    ("<1", 0.0, 1.0),
    ("1-1.5", 1.0, 1.5),
    ("1.5-3", 1.5, 3.0),
    ("3-5", 3.0, 5.0),
    ("5-8", 5.0, 8.0),
    (">=8", 8.0, np.inf),
]


def sc_headline(sc_path):
    d = json.load(open(sc_path))
    m, e = d["metrics"], d["ellipse"]["by_sample"]
    return dict(
        fp=d["test_set"]["fingerprint_sha256"],
        epoch=d["training"]["best_epoch"],
        res_s1=100 * m["trueE"]["1"]["resolution"],
        res_s2=100 * m["trueE"]["2"]["resolution"],
        res_s3=100 * m["trueE"]["3"]["resolution"],
        res_all=100 * m["trueE"]["all"]["resolution"],
        bias_s1=100 * m["trueE"]["1"]["bias"],
        bias_s2=100 * m["trueE"]["2"]["bias"],
        bias_s3=100 * m["trueE"]["3"]["bias"],
        bias_all=100 * m["trueE"]["all"]["bias"],
        lep_res_all=100 * m["trueLepE"]["all"]["resolution"],
        ell_s1=100 * e["1"]["fraction"],
        ell_s2=100 * e["2"]["fraction"],
        ell_s3=100 * e["3"]["fraction"],
        ell_all=100 * e["all"]["fraction"],
    )


def run_pick_epoch_natural(name, rd, out_dir):
    cmd = [
        sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/pick_epoch.py"),
        rd, "--out-dir", out_dir, "--rules", "unweighted_smoothed", "unweighted_trough",
    ]
    env = dict(os.environ, PYTHONPATH=REPO)
    res = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    print(f"[pick_epoch] {name}: {res.stdout.strip()}", flush=True)


def score_b2n_epoch24(rd, out_ep24):
    """Infer B2n epoch 24 on the test set and run scorecard.py into out_ep24."""
    (md,) = glob.glob(os.path.join(rd, "model_*"))
    cfg = json.load(open(os.path.join(md, "input.json")))
    meta = json.load(open(os.path.join(md, "checkpoint_metadata.json")))
    ckpt24 = os.path.join(md, "last_model_epoch_0024.zip")
    from pcnumu.core import epochs as ep_mod  # pylint: disable=C0415
    rows, _, _ = ep_mod.parse_log(os.path.join(rd, "train.log"))
    row24 = rows[24]
    pdir = os.path.join(out_ep24, "picked_ep24")
    sdir = os.path.join(out_ep24, "scorecard_ep24")
    out_csv = os.path.join(pdir, "result.csv")
    if not os.path.exists(out_csv):
        os.makedirs(pdir, exist_ok=True)
        pick_epoch.infer(cfg, {ckpt24: out_csv})
        shutil.copyfile(os.path.join(md, "input.json"), os.path.join(pdir, "input.json"))
        link_path = os.path.join(pdir, os.path.basename(ckpt24))
        if not os.path.lexists(link_path):
            os.symlink(ckpt24, link_path)
    pick_meta = dict(meta, best_model={"epoch": 24, "validation_loss": row24[1], "filename": os.path.basename(ckpt24)},
                     pick={"rule": "last_epoch", "objective": "last_epoch", "objective_value": row24[3],
                           "replay_stop_epoch": None})
    report.write_json(os.path.join(pdir, "checkpoint_metadata.json"), pick_meta)
    if not os.path.exists(os.path.join(sdir, "scorecard.json")):
        if os.path.exists(sdir):
            shutil.rmtree(sdir)
        env = dict(os.environ, PYTHONPATH=REPO)
        subprocess.run([sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), rd,
                        "--model-dir", pdir, "--out-dir", sdir], env=env, check=True)
    return pdir, sdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=a.resume)

    # --- Task 2: Run extended pick_epoch.py on all 5 runs ---
    task2_rows = []
    ref_fp = None

    # Include r08 reference scorecard (job 132, early-stopped ep 17)
    r08_sc = sc_headline(os.path.join(R08_REF, "scorecard", "scorecard.json"))
    ref_fp = r08_sc["fp"]
    task2_rows.append(dict(run="r08_per-sample-flat", rule="early_stop_ref", **r08_sc))

    for name, rd in RUNS:
        nat_dir = os.path.join(out, "natural_picks", name)
        if not (a.resume and os.path.exists(os.path.join(nat_dir, "picks.json"))):
            run_pick_epoch_natural(name, rd, nat_dir)
        old_picks = json.load(open(os.path.join(rd, "picks", "picks.json")))
        new_picks = json.load(open(os.path.join(nat_dir, "picks.json")))
        assert old_picks["test_fingerprint"] == ref_fp and new_picks["test_fingerprint"] == ref_fp

        for rule in ("raw", "smoothed", "replay_r08"):
            if rule in old_picks["picks"]:
                h = sc_headline(os.path.join(rd, "picks", f"scorecard_{rule}", "scorecard.json"))
                assert h["fp"] == ref_fp
                task2_rows.append(dict(run=name, rule=rule, **h))
        for rule in ("unweighted_smoothed", "unweighted_trough"):
            if rule in new_picks["picks"]:
                h = sc_headline(os.path.join(nat_dir, f"scorecard_{rule}", "scorecard.json"))
                assert h["fp"] == ref_fp
                task2_rows.append(dict(run=name, rule=rule, **h))

    with open(os.path.join(out, "task2_scorecards.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task2_rows[0].keys()))
        w.writeheader()
        w.writerows(task2_rows)

    # --- Task 4: B2n at epochs 4, 8, 22, 24 ---
    b2n_rd = f"{RUNS_ROOT}/r11/r11_sampler-B2n/fhc"
    pdir24, sdir24 = score_b2n_epoch24(b2n_rd, os.path.join(out, "b2n_ep24"))
    h24 = sc_headline(os.path.join(sdir24, "scorecard.json"))
    assert h24["fp"] == ref_fp

    b2n_epochs = [
        (4, "raw (ep 4)", os.path.join(b2n_rd, "picks", "picked_raw"), os.path.join(b2n_rd, "picks", "scorecard_raw")),
        (8, "smoothed (ep 8)", os.path.join(b2n_rd, "picks", "picked_smoothed"), os.path.join(b2n_rd, "picks", "scorecard_smoothed")),
        (22, "unw_smoothed (ep 22)", os.path.join(out, "natural_picks", "r11_sampler-B2n", "picked_unweighted_smoothed"),
         os.path.join(out, "natural_picks", "r11_sampler-B2n", "scorecard_unweighted_smoothed")),
        (24, "last (ep 24)", pdir24, sdir24),
    ]

    # Load test predictions for each of the 4 B2n epochs and compute per-(sample, trueE bin) bias & resolution
    (b2n_md,) = glob.glob(os.path.join(b2n_rd, "model_*"))
    b2n_cfg = json.load(open(os.path.join(b2n_md, "input.json")))

    b2n_headline = {}
    b2n_bin_rows = []
    plot_data = {}

    for ep_num, label, pdir, sdir in b2n_epochs:
        b2n_headline[ep_num] = dict(label=label, **sc_headline(os.path.join(sdir, "scorecard.json")))
        smp, true_d, pred_d, fp = data.load_test_predictions(b2n_cfg, pdir)
        assert fp == ref_fp
        tE = true_d["trueE"]
        pE = pred_d["trueE"]
        rE = met.relative_error(pE, tE)
        rL = met.relative_error(pred_d["trueLepE"], true_d["trueLepE"])
        for sk, _ in met.SAMPLES:
            ms = met.sample_mask(smp, sk)
            for bname, lo, hi in E_BINS:
                m = ms & (tE >= lo) & (tE < hi)
                sE = met.stats(rE[m])
                sL = met.stats(rL[m])
                row = dict(
                    epoch=ep_num, label=label, sample=sk, bin=bname, n=sE["n"],
                    trueE_bias_pct=100 * sE["bias"],
                    trueE_res_pct=100 * sE["res"],
                    trueE_q16_pct=100 * float(np.percentile(rE[m], 16)),
                    trueE_q84_pct=100 * float(np.percentile(rE[m], 84)),
                    trueE_band10_pct=100 * sE["f10"],
                    trueLepE_bias_pct=100 * sL["bias"],
                    trueLepE_res_pct=100 * sL["res"],
                )
                b2n_bin_rows.append(row)
                plot_data[(ep_num, sk, bname)] = row

    with open(os.path.join(out, "task4_b2n_by_sample_energy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b2n_bin_rows[0].keys()))
        w.writeheader()
        w.writerows(b2n_bin_rows)

    # Plot Task 4: Resolution and Bias by sample (S1, S2, S3) and energy bin across epochs 4, 8, 22, 24
    style.use()
    import matplotlib.pyplot as plt  # pylint: disable=C0415
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    x = np.arange(len(E_BINS))
    xlabels = [b[0] for b in E_BINS]
    ep_colors = {4: style.SERIES[0]["color"], 8: style.SERIES[1]["color"],
                 22: style.SERIES[2]["color"], 24: style.SERIES[3]["color"]}
    ep_markers = {4: "o", 8: "s", 22: "*", 24: "^"}

    for col_i, sk in enumerate(("1", "2", "3")):
        ax_res = axes[0, col_i]
        ax_bias = axes[1, col_i]
        for ep_num, label, _, _ in b2n_epochs:
            res_y = [plot_data[(ep_num, sk, b[0])]["trueE_res_pct"] for b in E_BINS]
            bias_y = [plot_data[(ep_num, sk, b[0])]["trueE_bias_pct"] for b in E_BINS]
            ms = 9 if ep_num == 22 else 6
            ax_res.plot(x, res_y, color=ep_colors[ep_num], marker=ep_markers[ep_num], ms=ms, lw=1.8, label=label)
            ax_bias.plot(x, bias_y, color=ep_colors[ep_num], marker=ep_markers[ep_num], ms=ms, lw=1.8, label=label)
        ax_res.set_title(f"Sample {sk}", fontsize=11.5)
        ax_res.axvspan(3.6, 4.4, color="gold", alpha=0.18, lw=0)
        ax_bias.axvspan(3.6, 4.4, color="gold", alpha=0.18, lw=0)
        ax_bias.axhline(0.0, color=style.MUTED, ls="--", lw=1.0)
        ax_bias.set_xticks(x)
        ax_bias.set_xticklabels(xlabels)
        ax_bias.set_xlabel("True neutrino energy bin (GeV)", fontsize=10)
        if col_i == 0:
            ax_res.set_ylabel("trueE resolution, (q84−q16)/2 (%)", fontsize=10)
            ax_bias.set_ylabel("trueE median bias, median((pred−true)/true) (%)", fontsize=10)
            ax_res.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("r11_sampler-B2n (FHC test set): trueE resolution & bias at epochs 4, 8, 22 (natural), 24\n(shaded: 5–8 GeV tail)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    style.save(fig, out, "b2n_test_res_bias_by_epoch",
               caption="r11_sampler-B2n FHC test-set trueE resolution (top) and median relative bias (bottom) by sample and true-energy bin at epochs 4 (matched raw min), 8 (matched smoothed), 22 (unweighted smoothed natural pick), and 24 (last epoch). Shaded column highlights 5-8 GeV.")

    report.write_json(os.path.join(out, "summary.json"), dict(
        test_fingerprint=ref_fp,
        task2_scorecards=task2_rows,
        task4_b2n_headline=b2n_headline,
        task4_b2n_5to8={
            f"ep{ep_num}_S{sk}": plot_data[(ep_num, sk, "5-8")]
            for ep_num, _, _, _ in b2n_epochs for sk in ("1", "2", "3", "all")
        },
    ))

    print("\n=== TASK 2: TEST SCORECARDS (headline window 0.5-6 GeV, %) ===")
    print(f"{'run':20s} {'rule':20s} {'ep':>3s} | {'res S1':>6s} {'S2':>6s} {'S3':>6s} {'all':>6s} | {'bias all':>8s} | {'ell S1':>6s} {'S2':>6s} {'S3':>6s} {'all':>6s}")
    for r in task2_rows:
        print(f"{r['run']:20s} {r['rule']:20s} {r['epoch']:3d} | {r['res_s1']:6.2f} {r['res_s2']:6.2f} {r['res_s3']:6.2f} {r['res_all']:6.2f} | "
              f"{r['bias_all']:+8.2f} | {r['ell_s1']:6.1f} {r['ell_s2']:6.1f} {r['ell_s3']:6.1f} {r['ell_all']:6.1f}")

    print("\n=== TASK 4: B2n 5-8 GeV TAIL (trueE res & bias, %) ===")
    for sk in ("1", "2", "3", "all"):
        print(f"  Sample {sk} (5-8 GeV, n={plot_data[(4, sk, '5-8')]['n']}):")
        for ep_num, label, _, _ in b2n_epochs:
            d = plot_data[(ep_num, sk, "5-8")]
            print(f"    ep {ep_num:2d} ({label:20s}): res={d['trueE_res_pct']:6.2f}%, bias={d['trueE_bias_pct']:+6.2f}%, |r|<10%={d['trueE_band10_pct']:5.1f}%, lep_res={d['trueLepE_res_pct']:5.2f}%")


if __name__ == "__main__":
    main()
