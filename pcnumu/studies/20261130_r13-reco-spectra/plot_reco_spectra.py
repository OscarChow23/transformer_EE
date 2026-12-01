#!/usr/bin/env python
"""Reconstructed neutrino energy (E_nu^reco) distributions vs true E_nu^true across R05-R13 models (FHC).

Reads saved predictions from each model's scorecard (never smoke runs, equal test-set fingerprint
verified). Produces per sample (S3, S2, S2+S3, S1), for both unoscillated and oscillated (Asimov Z)
weights:
  - spectra_grid_{unosc,osc}.{png,pdf,txt}: small-multiples grid (1 panel per model vs True)
  - spectra_overlay_{unosc,osc}.{png,pdf,txt}: 6 key family representatives overlaid + Reco/True ratio
  - summary.md / metrics.csv: quantitative Reco-vs-True shape agreement (L1, chi2/dof in 1-3 & 0.5-6 GeV)

Usage:
    CUDA_VISIBLE_DEVICES= python -I pcnumu/studies/20261130_r13-reco-spectra/plot_reco_spectra.py OUT_DIR
"""
import argparse
import csv
import datetime
import json
import os
import shlex
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, os.path.join(REPO, "pcnumu/eval")]
from pcnumu.core import data, oscillation as osc, report, style  # noqa: E402
from pcnumu.eval import compare  # noqa: E402

RUNS_ROOT = compare.RUNS_ROOT
WIN7_PICKS = "/data/nova/chow/pcnumu-analysis/studies/20261130_r13-win7-comparison/win7_picks"
SAMPLES = ("3", "2", "23", "1")
BINS = np.arange(0.0, 6.0 + 1e-9, 0.1)

# (label, scorecard_json_path, in_overlay)
MODELS = [
    ("r05 (ep25)", f"{RUNS_ROOT}/r05_v3data-allsamples_v3features/fhc/scorecard/scorecard.json", False),
    ("r06 (ep34)", f"{RUNS_ROOT}/r06_flat-alpha001/fhc/scorecard/scorecard.json", False),
    ("r08 (ep21)", f"{RUNS_ROOT}/r08_per-sample-flat/fhc/scorecard/scorecard.json", True),
    ("r08-50ep (Win7 ep29)", f"{WIN7_PICKS}/r11_r08-50ep/scorecard_win7_ep29/scorecard.json", False),
    ("cosFG-50ep (sm ep47)", f"{RUNS_ROOT}/r10/r10_cos-flipgreen-50ep/fhc/picks/scorecard_smoothed/scorecard.json", True),
    ("B2n (r08-rep ep18)", f"{RUNS_ROOT}/r11/r11_sampler-B2n/fhc/picks/scorecard_replay_r08/scorecard.json", True),
    ("P25-a0.5 s1 (r08-rep ep21)", f"{RUNS_ROOT}/r12/r12_b2n-lin-P25-a0.5/fhc/picks/scorecard_replay_r08/scorecard.json", True),
    ("P25-a0.5 s3 (Win7 ep19)", f"{WIN7_PICKS}/r13_b2n-lin-P25-a0.5-seed3/scorecard_win7_ep19/scorecard.json", False),
    ("flat-ext (sm ep46)", f"{RUNS_ROOT}/r12/r12_flat-ext/fhc/picks/scorecard_smoothed/scorecard.json", False),
    ("s1none s1 (Win7 ep42)", f"{WIN7_PICKS}/r12_flat-ext-s1none/scorecard_win7_ep42/scorecard.json", True),
    ("s1none-100ep (raw ep71)", f"{RUNS_ROOT}/r13/r13_s1none-100ep/fhc/picks/scorecard_raw/scorecard.json", False),
    ("s1none-P50-a0.5 (sm ep46)", f"{RUNS_ROOT}/r13/r13_s1none-lin-P50-a0.5/fhc/picks/scorecard_smoothed/scorecard.json", True),
]


def load_models():
    """Load predictions from each scorecard using compare.load_all for exact alignment & fingerprint verification."""
    resolved = []
    for label, sc_path, in_ov in MODELS:
        if not os.path.exists(sc_path):
            sys.exit(f"Missing scorecard: {sc_path}")
        card = json.load(open(sc_path))
        resolved.append(dict(
            label=label, trial=card.get("model_phys_name", label),
            scorecard_path=sc_path, scorecard_sha256=data.sha256_file(sc_path),
            scorecard=card, model_dir=card["model_dir"], in_overlay=in_ov,
        ))
    ref, id_scan = compare.load_all(resolved, "123")
    return resolved, ref, id_scan


def shape_metrics(h_true, h_reco):
    """L1 shape distance (unit-normalised over [0.5, 6) and [1, 3) GeV) and RMS log-ratio."""
    centres = 0.5 * (BINS[:-1] + BINS[1:])
    m_all = (centres >= 0.5) & (centres < 6.0)
    m_dip = (centres >= 1.0) & (centres < 3.0)
    # Total variation / L1 between histograms normalised over [0.5, 6)
    ht = h_true[m_all] / np.maximum(h_true[m_all].sum(), 1e-12)
    hr = h_reco[m_all] / np.maximum(h_reco[m_all].sum(), 1e-12)
    l1_05_6 = 0.5 * float(np.sum(np.abs(hr - ht))) * 100.0  # percent of events displaced
    # Dip [1, 3) GeV relative bin-count error (unnormalised ratio RMS and L1)
    ratio_dip = h_reco[m_dip] / np.maximum(h_true[m_dip], 1e-12)
    rms_dip_pct = float(np.sqrt(np.mean((ratio_dip - 1.0) ** 2))) * 100.0
    max_dev_dip_pct = float(np.max(np.abs(ratio_dip - 1.0))) * 100.0
    # Yield ratio in [1, 3) GeV
    yield_ratio_dip = float(h_reco[m_dip].sum() / np.maximum(h_true[m_dip].sum(), 1e-12))
    return l1_05_6, rms_dip_pct, max_dev_dip_pct, yield_ratio_dip


def draw_grid(sample, true_e, models, w, w_name, out_dir):
    """3x4 small-multiples grid: 1 panel per model showing True (shaded) vs Reco (line) over [0, 6] GeV."""
    n = len(models)
    ncols, nrows = 4, 3
    fig, axes = style.figure(ncols=ncols, nrows=nrows, size=(4.0, 3.2), sharex=True, sharey=True)
    h_true = np.histogram(true_e, BINS, weights=w)[0]
    ymax = float(h_true.max()) * 1.28
    sname = compare.sample_label(sample)
    w_tag = "unoscillated" if w_name == "unosc" else "oscillated (Asimov Z)"

    for ax, mod in zip(axes.flat, models):
        reco_e = mod["_reco"]
        h_reco = np.histogram(reco_e, BINS, weights=w)[0]
        l1, rms_dip, _, y_dip = shape_metrics(h_true, h_reco)
        ax.stairs(h_true, BINS, fill=True, color="#d0d0d0", label="True $E_\\nu$")
        ax.stairs(h_reco, BINS, color=style.SERIES[1]["color"], lw=1.5, label="Reco $E_\\nu$")
        ax.axvspan(1.0, 3.0, color="#000000", alpha=0.04, zorder=0)
        ax.set_xlim(0.0, 6.0)
        ax.set_ylim(0.0, ymax)
        ax.text(0.96, 0.94, f"{mod['label']}\nL1={l1:.2f}% · dip RMS={rms_dip:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        style.labels(ax, style.E_RECO.replace("energy", "or true energy"), None)
    for ax in axes[:, 0]:
        style.labels(ax, None, "Events / 0.1 GeV" if w_name == "unosc" else "Osc. weight / 0.1 GeV")
    axes[0, 0].legend(loc="upper left", fontsize=8.5, frameon=False)
    style.header(axes[0, 0], f"Reconstructed vs true neutrino energy ({w_tag})", f"FHC · {sname}")
    fig.tight_layout()
    style.save(
        fig, out_dir, f"spectra_grid_{w_name}",
        caption=(
            f"FHC {sname} test events ({w_tag}), 0.1 GeV bins over [0, 6] GeV (shaded grey = true, blue = "
            "reconstructed; 1-3 GeV oscillation region lightly shaded). Same test-set fingerprint across all 12 "
            "models. L1 = half-sum of absolute bin-fraction differences over [0.5, 6) GeV; dip RMS = RMS of "
            "(Reco/True - 1) across 0.1 GeV bins in [1, 3) GeV. All r08-r13 models are no-noise."
        ),
    )


def draw_overlay(sample, true_e, models, w, w_name, out_dir):
    """Overlay of key family representatives vs True with Reco/True ratio panel underneath."""
    ov_models = [m for m in models if m["in_overlay"]]
    h_true = np.histogram(true_e, BINS, weights=w)[0]
    fig, (ax1, ax2) = style.figure(nrows=2, size=(8.4, 3.4), sharex=True,
                                   gridspec_kw=dict(height_ratios=(3, 1.25), hspace=0.05))
    sname = compare.sample_label(sample)
    w_tag = "unoscillated" if w_name == "unosc" else "oscillated (Asimov Z)"

    ax1.stairs(h_true, BINS, fill=True, color="#d4d4d4", label="True $E_\\nu^{\\rm true}$")
    ax1.stairs(h_true, BINS, color=style.INK, lw=1.0, alpha=0.5)
    for i, mod in enumerate(ov_models):
        st = style.SERIES[i]
        h_reco = np.histogram(mod["_reco"], BINS, weights=w)[0]
        ax1.stairs(h_reco, BINS, color=st["color"], ls=st["ls"], lw=1.7, label=mod["label"])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(h_true > 0, h_reco / h_true, np.nan)
        ax2.stairs(ratio, BINS, color=st["color"], ls=st["ls"], lw=1.6)

    ax1.axvspan(1.0, 3.0, color="#000000", alpha=0.035, zorder=0)
    ax2.axvspan(1.0, 3.0, color="#000000", alpha=0.035, zorder=0)
    ax2.axhline(1.0, color=style.INK, lw=0.9, ls=":")
    ax1.set_xlim(0.0, 6.0)
    ax1.set_ylim(0.0, float(h_true.max()) * 1.22)
    ax2.set_ylim(0.65, 1.35)
    style.header(ax1, f"Reconstructed vs true spectrum ({w_tag})", f"FHC · {sname}")
    style.labels(ax1, None, "Events / 0.1 GeV" if w_name == "unosc" else "Osc. weight / 0.1 GeV")
    style.labels(ax2, "Neutrino energy (GeV)", "Reco / True")
    ax1.legend(loc="upper right", fontsize=9.5, ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.05)
    style.save(
        fig, out_dir, f"spectra_overlay_{w_name}",
        caption=(
            f"FHC {sname} test events ({w_tag}), 0.1 GeV bins. Top: true neutrino energy (shaded grey) vs "
            "reconstructed energy for key family representatives (r08, cosFG-50ep, B2n, P25-a0.5, s1none Win7 ep42, "
            "s1none-P50-a0.5). Bottom: bin-by-bin Reco/True ratio (ratio of 1 = exact spectrum match). "
            "Same test-set fingerprint; all r08-r13 models are no-noise."
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir")
    args = ap.parse_args()
    out_root = os.path.abspath(args.out_dir)
    if os.path.exists(out_root):
        sys.exit(f"Refusing to overwrite {out_root}")

    style.use()
    models, ref, id_scan = load_models()
    os.makedirs(out_root)

    md = [
        "# Reconstructed vs True Neutrino Energy Spectra (FHC, `training_v3` test set)",
        "",
        f"Test-set fingerprint `{ref['fp'][:12]}` (0.1 GeV bins over `[0, 6)` GeV). Lower **L1 [0.5, 6)** and "
        "**Dip RMS [1, 3)** mean the reconstructed energy distribution matches the true distribution more closely.",
        "",
    ]
    csv_rows = []
    for sample in SAMPLES:
        sel = np.isin(ref["smp"], list(sample))
        true_e = ref["true"]["trueE"][sel]
        for mod in models:
            mod["_reco"] = mod["pred_all"]["trueE"][sel]

        weights = {
            "unosc": np.ones(true_e.size),
            "osc": osc.p_mumu(true_e, osc.ASIMOV_Z, antineutrino=False, matter=True),
        }
        s_dir = os.path.join(out_root, "fhc", f"s{sample}")
        os.makedirs(s_dir)

        md += [f"## {compare.sample_label(sample)} (N={true_e.size:,})", ""]
        for w_name, w in weights.items():
            draw_grid(sample, true_e, models, w, w_name, s_dir)
            draw_overlay(sample, true_e, models, w, w_name, s_dir)

            h_true = np.histogram(true_e, BINS, weights=w)[0]
            w_title = "Unoscillated" if w_name == "unosc" else "Oscillated (Asimov Z)"
            md += [f"### {w_title}", ""]
            hdr = ["Model", "L1 [0.5, 6) ↓ [%]", "Dip RMS [1, 3) ↓ [%]", "Dip max |dev| [%] ↓", "Dip yield Reco/True →1"]
            rows = []
            for mod in models:
                h_reco = np.histogram(mod["_reco"], BINS, weights=w)[0]
                l1, rms_d, max_d, yr = shape_metrics(h_true, h_reco)
                rows.append([mod["label"], f"{l1:.2f}", f"{rms_d:.2f}", f"{max_d:.1f}", f"{yr:.3f}"])
                csv_rows.append(dict(
                    sample=sample, weighting=w_name, model=mod["label"],
                    l1_05_6_pct=round(l1, 4), dip_rms_pct=round(rms_d, 4),
                    dip_max_dev_pct=round(max_d, 2), dip_yield_ratio=round(yr, 4),
                ))
            md += [report.table(hdr, rows), ""]

    with open(os.path.join(out_root, "summary.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_root, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    report.write_json(os.path.join(out_root, "provenance.json"), dict(
        script=os.path.abspath(__file__),
        code=data.code_version(),
        code_hashes=data.code_hashes(os.path.abspath(__file__), compare.__file__),
        command=shlex.join([sys.executable, "-I"] + sys.argv),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        test_fingerprint_sha256=ref["fp"], id_scan=id_scan,
        models=[dict(label=m["label"], scorecard=m["scorecard_path"], scorecard_sha256=m["scorecard_sha256"])
                for m in models],
    ))
    print(f"Done! Wrote reconstructed spectra to {out_root}")


if __name__ == "__main__":
    main()
