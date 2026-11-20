"""CPU preflight of the four r11 sampler trials on the full training files (no training), one horn per process.

    python -I pcnumu/studies/20261120_sampler-preflight/preflight.py --horn fhc --out OUT
    python -I pcnumu/studies/20261120_sampler-preflight/preflight.py --horn rhc --out OUT      (same OUT, in parallel)

Code plan pcnumu-analysis/plans/r08-comparisons-20261119/sampler-implementation.md section 8; criteria from plan.md
section 3 "Preflight". For each trial the real loader is built from r08's effective config for the horn plus the trial's
`sampler` block (from its resolved spec), and the loader's own sampler draws 1 and 3 epochs (seed 1). Gates:
  - train and valid cell counts equal the frozen study counts (counts_{horn}.npz), so the rates are the plan's numbers;
  - per (sample, cell) with >= 5 expected draws: |pull| <= 4 after 1 and after 3 epochs, chi2/ndf <= 1.5
    (B2n: the guaranteed pass is subtracted, only the extra draws are random);
  - each sample's observed level over its flat cells within 3% of the expected (edges: 1 GeV to the edge, flat8: 1-8);
  - observed distinct-event share within 1 point of expectation; B2n draws every event every epoch;
  - the loader's sampler has the configured method, rates and draw count; a fresh sampler with the same seed repeats
    epoch 0, and epochs differ;
  - collated validation weights: column 0 = rate / mean_valid(rate), column 1 = r08's PerSampleFlatWeights refitted
    independently on the train rows, both exactly (float32);
  - fhc run only: the model's initial weights are the same with and without the sampler (2% smoke file).
Reported, observed next to expected: most draws of one event per epoch, the S1 2-2.25 GeV draws per event, S1/S2/S3
draw shares, matched validation ESS, and for A-flat8 the S1 6-8 GeV cells. The drawn spectrum per sample stands in for
the job's flattening plot. Writes summary_<horn>.md/.json/.sha256 and drawn_spectrum_<horn>.* into OUT.
"""
import argparse
import copy
import hashlib
import json
import os
import sys

import numpy as np
import polars as pl
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "pcnumu", "loop"))
import loop  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import code_hashes, code_version, sha256_file  # noqa: E402
from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # noqa: E402
from transformer_ee.model import create_model  # noqa: E402
from transformer_ee.utils import sampler as smp  # noqa: E402
from transformer_ee.utils.weights import PerSampleFlatWeights  # noqa: E402

TRIALS = ["r11_sampler-A", "r11_sampler-A-flat8", "r11_sampler-B2n", "r11_sampler-Ccap10"]
R08 = "/data/nova/chow/pcnumu-runs/r08_per-sample-flat/{}/effective_config.json"
COUNTS = "/data/nova/chow/pcnumu-analysis/studies/20261119_sampler-target-options/counts_{}.npz"
SMOKE = ("/data/nova/chow/transformerEE/datasets/mprod6_1/training_v3/derived/"
         "dataset_transformer_ee_fd_fhc_nonswap_training_v3_split_v3features_smoke.csv")
PULL_MAX, CHI2_MAX, LEVEL_TOL, DISTINCT_TOL = 4.0, 1.5, 0.03, 0.01
S1_PEAK = int(np.flatnonzero(smp.CELL_LO == 2.0)[0])  # the 2-2.25 GeV cell


def frozen_cells(horn, split):
    fine = np.load(COUNTS.format(horn))[f"n_{split}"]
    out = np.zeros((3, smp.NC))
    np.add.at(out.T, smp._cells(0.25 * np.arange(fine.shape[1])), fine.T)  # pylint: disable=W0212
    return out


def ys(ds):
    return ds.df["trueE"].cast(pl.Float64).to_numpy(), ds.df["sample"].to_numpy()


def flat_cells(sc, k):
    if sc["target"] == "flat8":
        return smp.INNER
    edge = float({int(a): b for a, b in sc["edges"].items()}[k])
    return smp.INNER[smp.CELL_HI[smp.INNER] <= edge + 1e-9]


def check_trial(name, sc, horn, fails):
    """Build the trial's loader; check its sampler's draws and its collated validation weights."""
    cfg = json.load(open(R08.format(horn)))
    cfg["sampler"] = copy.deepcopy(sc)
    cfg = json.loads(json.dumps(cfg))
    train, valid, _, _ = get_train_valid_test_dataloader(cfg)
    sampler = train.sampler
    (y, s), (yv, sv) = ys(train.dataset), ys(valid.dataset)
    n, nv = smp.cell_counts(y, s), smp.cell_counts(yv, sv)
    table = smp.fit_rates(y, s, sc)
    rates = smp.rates_of(table, y, s)
    f = {"train_rows": int(n.sum()), "valid_rows": int(nv.sum())}
    fail = lambda msg: fails.append(f"{horn} {name}: {msg}")
    for split, got in (("train", n), ("valid", nv)):
        if not np.array_equal(got, frozen_cells(horn, split)):
            fail(f"{split} cell counts differ from the frozen study counts")
    want_len = (2 if sc["method"] == "B2n" else 1) * len(rates)
    if not isinstance(sampler, smp.BalancedSampler) or sampler.method != sc["method"] or len(sampler) != want_len \
            or not np.array_equal(sampler.rates.numpy(), rates):
        fail("the loader's sampler is not the configured one")
    e0 = list(sampler)
    if e0 != list(smp.BalancedSampler(rates, sc["method"], cfg["seed"])):
        fail("a fresh sampler with the same seed does not repeat epoch 0")
    list(sampler)
    list(sampler)
    counts = np.stack(sampler.counts).astype(np.int64)
    if np.array_equal(counts[0], counts[1]):
        fail("epochs 0 and 1 drew the same events")
    lab, cell = smp._labels(s) - 1, smp._cells(y)  # pylint: disable=W0212

    def per_cell(c):
        out = np.zeros((3, smp.NC))
        np.add.at(out, (lab, cell), c)
        return out

    pass_ = n if sc["method"] == "B2n" else 0
    for k in (1, 3):
        obs, exp = per_cell(counts[:k].sum(0)) - k * pass_, k * (table * n - pass_)
        ok = exp >= 5
        pull = (obs - exp)[ok] / np.sqrt(exp[ok])
        f[f"pull_max_{k}"], f[f"chi2_ndf_{k}"] = float(np.abs(pull).max()), float((pull ** 2).mean())
        if f[f"pull_max_{k}"] > PULL_MAX or f[f"chi2_ndf_{k}"] > CHI2_MAX:
            fail(f"{k} epoch(s): max |pull| {f[f'pull_max_{k}']:.2f}, chi2/ndf {f[f'chi2_ndf_{k}']:.2f}")
    obs3, exp3 = per_cell(counts.sum(0)) / 3, table * n  # draws per epoch per cell
    f["flat_level_ratio"] = []
    for i, k in enumerate(smp.SAMPLES):
        fc = flat_cells(sc, k)
        ratio = obs3[i, fc].sum() / exp3[i, fc].sum()
        f["flat_level_ratio"].append(float(ratio))
        if abs(ratio - 1) > LEVEL_TOL:
            fail(f"S{k} flat level {ratio:.3f} of expected")
    dist = (counts > 0).mean(1)
    dist_exp = 1.0 if sc["method"] == "B2n" else float(np.mean(1 - np.exp(-rates)))
    if np.abs(dist - dist_exp).max() > DISTINCT_TOL or (sc["method"] == "B2n" and (counts < 1).any()):
        fail(f"distinct events {dist.round(4).tolist()} vs expected {dist_exp:.4f}")
    if (counts.sum(1) != len(sampler)).any():
        fail("an epoch's draws do not sum to len(sampler)")
    s1 = (lab == 0) & (cell == S1_PEAK)
    i, c = np.unravel_index(np.argmax(np.where(n > 0, table, 0)), table.shape)
    f.update(draws_per_epoch=int(len(sampler)), max_rate=float(table[i, c]),
             max_rate_cell=f"S{i + 1} {smp.CELL_LO[c]:g}-{smp.CELL_HI[c]:g} GeV",
             max_drawn=[int(x) for x in counts.max(1)], distinct=dist.tolist(), distinct_expected=dist_exp,
             s1_peak_draws_per_event=float(counts[:, s1].mean()), s1_peak_rate=float(table[0, S1_PEAK]),
             shares_observed=(obs3.sum(1) / obs3.sum()).tolist(), shares_expected=(exp3.sum(1) / exp3.sum()).tolist())
    if sc["target"] == "flat8":
        f["s1_6to8_cells"] = [dict(cell=f"{smp.CELL_LO[c]:g}-{smp.CELL_HI[c]:g}", n_train=int(n[0, c]),
                                   n_valid=int(nv[0, c]), rate=float(table[0, c]),
                                   drawn_per_event=float(obs3[0, c] / max(n[0, c], 1)),
                                   max_drawn=int(counts[:, (lab == 0) & (cell == c)].max()) if n[0, c] else 0)
                              for c in range(smp.NC) if 6 <= smp.CELL_LO[c] < 8]
    w = torch.cat([b[4] for b in valid]).numpy()
    r08 = PerSampleFlatWeights(y, s, **cfg["weight"]["kwargs"]).getweight(yv, sv).astype(np.float32)
    wm = smp.matched_weights(table, yv, sv)
    f["valid_matched_exact"] = bool(w.shape == (len(yv), 2) and np.array_equal(w[:, 0], wm))
    f["valid_r08_exact"] = bool(w.shape == (len(yv), 2) and np.array_equal(w[:, 1], r08))
    if not (f["valid_matched_exact"] and f["valid_r08_exact"]):
        fail("collated validation weights are not [matched, r08] exactly")
    f["valid_ess_frac"] = float(wm.astype(float).sum() ** 2 / (wm.astype(float) ** 2).sum() / wm.size)
    return f, obs3 / smp.WIDTH, n / smp.WIDTH


def initial_weights_unchanged():
    """Same seed -> same initial model weights with and without the sampler (loader built first, as in MVtrainer)."""
    digests = []
    for sampler_cfg in (None, {"target": "flat8", "method": "A"}):
        cfg = json.load(open(R08.format("fhc")))
        cfg.update(data_path=SMOKE)
        if sampler_cfg:
            cfg["sampler"] = sampler_cfg
        cfg = json.loads(json.dumps(cfg))
        torch.manual_seed(cfg["seed"])
        get_train_valid_test_dataloader(cfg)
        h = hashlib.sha256()
        for v in create_model(cfg).state_dict().values():
            h.update(v.cpu().numpy().tobytes())
        digests.append(h.hexdigest())
    return digests[0] == digests[1], digests


def plot_spectra(horn, spectra, natural, out):
    fig, axes = style.figure(3, 1, size=(5.0, 4.0))
    edges = np.r_[0.5, smp.CELL_LO[1:], 8.5]  # the <1 and >8 GeV cells drawn as 0.5 GeV wide
    for k, ax in enumerate(axes):
        for j, name in enumerate(TRIALS):
            ax.stairs(spectra[name][k], edges, color=style.SERIES[j]["color"], lw=1.6,
                      label=name.replace("r11_sampler-", ""))
        ax.stairs(natural[k], edges, color="0.6", ls="--", lw=1.2, label="natural (one pass)")
        style.labels(ax, "true neutrino energy (GeV)", "draws per GeV per epoch")
        style.tag(ax, f"{horn.upper()} S{k + 1}", loc="upper right")
        ax.set_yscale("log")
    axes[0].legend(fontsize=9, loc="lower left")
    style.save(fig, out, f"drawn_spectrum_{horn}", caption=f"""
Drawn training spectrum of the four r11 sampler trials ({horn.upper()}), per sample: observed draws per GeV per epoch
from each trial's own training loader sampler, averaged over 3 seeded epochs, full training split after the loader's
row drop. The <1 GeV and >8 GeV cells (all energies) are drawn as 0.5 GeV wide. Dashed: the natural spectrum (one
pass). B2n draws 2N per epoch, the others N. Stands in for the training job's flattening plot (skipped for samplers).""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horn", choices=("fhc", "rhc"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, f"summary_{a.horn}.json")):
        sys.exit(f"refusing to overwrite {a.out}/summary_{a.horn}.*")
    samplers = {}
    for t in TRIALS:
        cfg, r08 = loop.resolve(t)["fhc"], json.load(open(R08.format("fhc")))
        assert cfg["data_path"] == r08["data_path"] and cfg["weight"] == r08["weight"], t
        samplers[t] = cfg["sampler"]
    fails, facts, spectra, rows = [], {"horn": a.horn, "trial_samplers": samplers, "trials": {}}, {}, []
    same = None
    if a.horn == "fhc":
        same, digests = initial_weights_unchanged()
        facts["initial_weights_unchanged"] = dict(same=same, sha256=digests)
        if not same:
            fails.append("the model's initial weights change when the sampler is on")
    pct = lambda xs: "/".join(f"{x:.1%}" for x in xs)
    for name in TRIALS:
        f, spectra[name], natural = check_trial(name, samplers[name], a.horn, fails)
        facts["trials"][name] = f
        rows.append([name, f["draws_per_epoch"], f"{f['max_rate']:.1f} ({f['max_rate_cell']})",
                     "/".join(map(str, f["max_drawn"])), f"{f['s1_peak_draws_per_event']:.3f} ({f['s1_peak_rate']:.3f})",
                     f"{pct(f['distinct'])} ({f['distinct_expected']:.1%})",
                     f"{pct(f['shares_observed'])} ({pct(f['shares_expected'])})",
                     "/".join(f"{x:.3f}" for x in f["flat_level_ratio"]),
                     f"{f['pull_max_1']:.2f} / {f['pull_max_3']:.2f}", f"{f['chi2_ndf_1']:.2f} / {f['chi2_ndf_3']:.2f}",
                     f"{f['valid_ess_frac']:.1%}", f"{f['valid_matched_exact'] and f['valid_r08_exact']}"])
    plot_spectra(a.horn, spectra, natural, a.out)
    md = [f"# r11 sampler preflight, {a.horn.upper()} (CPU, full training file, each trial's own loader; no training)",
          "", f"Observed, with expected in brackets. Gates: |pull| <= {PULL_MAX:g} and chi2/ndf <= {CHI2_MAX:g} after 1 and "
          f"3 epochs; flat level within {LEVEL_TOL:.0%}; distinct share within {DISTINCT_TOL:.0%} point; train and valid "
          "cell counts equal the frozen study counts; validation weights exact.", "",
          report.table(["trial", "draws/epoch", "most expected draws of one event", "most drawn, epochs 0/1/2",
                        "S1 2-2.25 GeV draws per event", "distinct events drawn", "S1/S2/S3 shares",
                        "flat level S1/S2/S3", "max |pull| 1 / 3 ep", "chi2/ndf 1 / 3 ep", "matched valid ESS",
                        "valid weights exact"], rows), ""]
    cells = facts["trials"]["r11_sampler-A-flat8"]["s1_6to8_cells"]
    md += ["A-flat8, S1 cells 6-8 GeV:", "",
           report.table(["cell (GeV)", "train events", "valid events", "expected draws per event", "observed",
                         "most drawn in an epoch"],
                        [[c["cell"], c["n_train"], c["n_valid"], f"{c['rate']:.1f}", f"{c['drawn_per_event']:.1f}",
                          c["max_drawn"]] for c in cells]), ""]
    if a.horn == "fhc":
        md += [f"Initial model weights unchanged with the sampler on (smoke file, seed 1): {same}", ""]
    md += ["**Result: " + ("all checks pass.**" if not fails else "FAIL**\n\n" + "\n".join(f"- {x}" for x in fails))]
    facts["fails"] = fails
    facts["provenance"] = dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__), os.path.join(REPO, "transformer_ee/utils/sampler.py"),
                                os.path.join(REPO, "transformer_ee/dataloader/load.py"),
                                os.path.join(REPO, "transformer_ee/dataloader/pl_dataset.py")),
        command=" ".join([sys.executable] + sys.argv),
        inputs=dict(r08_config=R08.format(a.horn), r08_config_sha256=sha256_file(R08.format(a.horn)),
                    counts=COUNTS.format(a.horn), counts_sha256=sha256_file(COUNTS.format(a.horn))))
    with open(os.path.join(a.out, f"summary_{a.horn}.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, f"summary_{a.horn}.json"), facts, sidecar=True)
    print("\n".join(md))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
