"""CPU preflight of the four r11 sampler trials on the full training files, both horns (no training).

    python -I pcnumu/studies/20261120_sampler-preflight/preflight.py --out /data/nova/chow/pcnumu-analysis/studies/20261120_sampler-preflight

Code plan: pcnumu-analysis/plans/r08-comparisons-20261119/sampler-implementation.md, section 8. Per horn the real loader is
built once with r11_sampler-A's config (r08's effective config plus its `sampler` block). Then, for each trial's sampler
block (taken from its resolved spec), using the loader's own post-drop train and valid rows:
  1. train cell counts equal the frozen study counts (counts_{horn}.npz), so the rates are the plan's numbers;
  2. 3 epochs of draws with seed 1: per-cell draws against expectation (pull = (obs - exp) / sqrt(exp), B2n's guaranteed
     pass subtracted), most draws of one event per epoch, distinct events, S1/S2/S3 shares;
  3. sampler A's collated validation weights: column 0 equals rate / mean_valid(rate), column 1 equals r08's
     PerSampleFlatWeights refitted independently on the train rows, both exactly (float32);
and once, on the 2% smoke file: the model's initial weights are the same with and without the sampler.
The drawn spectrum per sample (draws per GeV per epoch) stands in for the job's flattening plot.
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
EPOCHS, PULL_MAX = 3, 5.0


def frozen_cells(horn):
    fine = np.load(COUNTS.format(horn))["n_train"]
    out = np.zeros((3, smp.NC))
    np.add.at(out.T, smp._cells(0.25 * np.arange(fine.shape[1])), fine.T)  # pylint: disable=W0212
    return out


def config(horn, sampler_cfg):
    cfg = json.load(open(R08.format(horn)))
    cfg["sampler"] = copy.deepcopy(sampler_cfg)
    return json.loads(json.dumps(cfg))


def ys(ds):
    return ds.df["trueE"].cast(pl.Float64).to_numpy(), ds.df["sample"].to_numpy()


def draw_check(name, table, y, s, n, fails):
    """3 epochs of draws: per-cell pulls, repetition, shares."""
    sc = TRIAL_SAMPLERS[name]
    rates = smp.rates_of(table, y, s)
    sampler = smp.BalancedSampler(rates, sc["method"], 1)
    for _ in range(EPOCHS):
        list(sampler)
    counts = np.stack(sampler.counts).astype(np.int64)
    cell = smp._cells(y)  # pylint: disable=W0212
    lab = smp._labels(s) - 1  # pylint: disable=W0212
    obs = np.zeros((3, smp.NC))
    np.add.at(obs, (lab, cell), counts.sum(0))
    exp = EPOCHS * table * n
    if sc["method"] == "B2n":  # the guaranteed pass is not random
        obs, exp = obs - EPOCHS * n, exp - EPOCHS * n
    ok = exp >= 5
    pull = np.where(ok, (obs - exp) / np.sqrt(np.where(ok, exp, 1)), 0.0)
    if np.abs(pull).max() > PULL_MAX:
        fails.append(f"{name}: a cell's draws are {np.abs(pull).max():.1f} sd from expectation")
    if sc["method"] == "B2n" and (counts < 1).any():
        fails.append(f"{name}: B2n missed an event in an epoch")
    if (counts.sum(1) != len(sampler)).any():
        fails.append(f"{name}: an epoch's draws do not sum to len(sampler)")
    exp_distinct = 1.0 if sc["method"] == "B2n" else float(np.mean(1 - np.exp(-rates)))
    shares = (table * n).sum(1) / (table * n).sum()
    i, c = np.unravel_index(np.argmax(np.where(n > 0, table, 0)), table.shape)
    return dict(pull_max=float(np.abs(pull).max()), chi2_ndof=float((pull[ok] ** 2).mean()),
                max_draws_per_epoch=[int(x) for x in counts.max(1)], max_rate=float(table[i, c]),
                max_rate_cell=f"S{i + 1} {smp.CELL_LO[c]:g}-{smp.CELL_HI[c]:g} GeV",
                distinct=[float(x) for x in (counts > 0).mean(1)], distinct_expected=exp_distinct,
                shares=shares.tolist(), draws_per_epoch=int(len(sampler)),
                drawn_per_gev=(obs / EPOCHS + (n if sc["method"] == "B2n" else 0)) / smp.WIDTH)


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
        net = create_model(cfg)
        h = hashlib.sha256()
        for v in net.state_dict().values():
            h.update(v.cpu().numpy().tobytes())
        digests.append(h.hexdigest())
    return digests[0] == digests[1], digests


def plot_spectra(horn, results, n, out):
    fig, axes = style.figure(3, 1, size=(5.0, 4.0))
    edges = np.r_[0.5, smp.CELL_LO[1:], 8.5]  # tails drawn as 0.5 GeV wide
    for k, ax in enumerate(axes):
        for j, name in enumerate(TRIALS):
            ax.stairs(results[name]["drawn_per_gev"][k], edges, color=style.SERIES[j]["color"], lw=1.6,
                      label=name.replace("r11_sampler-", ""))
        ax.stairs(n[k] / smp.WIDTH, edges, color="0.6", ls="--", lw=1.2, label="natural (one pass)")
        style.labels(ax, "true neutrino energy (GeV)", "draws per GeV per epoch")
        style.tag(ax, f"{horn.upper()} S{k + 1}")
        ax.set_yscale("log")
    axes[0].legend(fontsize=9, loc="lower right")
    style.save(fig, out, f"drawn_spectrum_{horn}", caption=f"""
Drawn training spectrum of the four r11 sampler trials ({horn.upper()}), per sample: observed draws per GeV per epoch,
averaged over {EPOCHS} seeded epochs on the full training split after the loader's row drop. Cells as in the plan;
the <1 GeV and >8 GeV cells are drawn as 0.5 GeV wide. Dashed: the natural spectrum (one pass). B2n draws 2N per
epoch, the others N. This stands in for the training job's flattening plot, which is skipped for sampler configs.""")


TRIAL_SAMPLERS = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite existing output folder {a.out}")
    os.makedirs(a.out)
    for t in TRIALS:
        cfg = loop.resolve(t)["fhc"]
        r08 = json.load(open(R08.format("fhc")))
        assert cfg["data_path"] == r08["data_path"] and cfg["weight"] == r08["weight"], t
        TRIAL_SAMPLERS[t] = cfg["sampler"]
    fails, facts = [], {"trial_samplers": TRIAL_SAMPLERS}
    same, digests = initial_weights_unchanged()
    facts["initial_weights_unchanged"] = dict(same=same, sha256=digests)
    if not same:
        fails.append("the model's initial weights change when the sampler is on")
    md = ["# r11 sampler preflight (CPU, full training files, no training)", ""]
    for horn in ("fhc", "rhc"):
        cfg = config(horn, TRIAL_SAMPLERS["r11_sampler-A"])
        train, valid, _, _ = get_train_valid_test_dataloader(cfg)
        y, s = ys(train.dataset)
        yv, sv = ys(valid.dataset)
        n = smp.cell_counts(y, s)
        f = facts[horn] = {"train_rows": int(n.sum()), "valid_rows": int(len(yv))}
        f["counts_equal_frozen"] = bool(np.array_equal(n, frozen_cells(horn)))
        if not f["counts_equal_frozen"]:
            fails.append(f"{horn}: train cell counts differ from the frozen study counts")
        w = torch.cat([b[4] for b in valid]).numpy()
        tA = smp.fit_rates(y, s, TRIAL_SAMPLERS["r11_sampler-A"])
        r08w = PerSampleFlatWeights(y, s, **cfg["weight"]["kwargs"]).getweight(yv, sv).astype(np.float32)
        f["valid_matched_exact"] = bool(np.array_equal(w[:, 0], smp.matched_weights(tA, yv, sv)))
        f["valid_r08_exact"] = bool(np.array_equal(w[:, 1], r08w))
        for k in ("valid_matched_exact", "valid_r08_exact"):
            if not f[k]:
                fails.append(f"{horn}: {k} is false")
        results, rows = {}, []
        for name in TRIALS:
            table = smp.fit_rates(y, s, TRIAL_SAMPLERS[name])
            rv = smp.rates_of(table, yv, sv)
            res = draw_check(name, table, y, s, n, fails)
            res["valid_ess_frac"] = float(rv.sum() ** 2 / (rv ** 2).sum() / rv.size)
            results[name] = res
            rows.append([name, res["draws_per_epoch"], f"{res['max_rate']:.1f} ({res['max_rate_cell']})",
                         "/".join(map(str, res["max_draws_per_epoch"])),
                         "/".join(f"{d:.1%}" for d in res["distinct"]) + f" (exp {res['distinct_expected']:.1%})",
                         "/".join(f"{x:.1%}" for x in res["shares"]), f"{res['valid_ess_frac']:.1%}",
                         f"{res['pull_max']:.2f}", f"{res['chi2_ndof']:.2f}"])
        plot_spectra(horn, results, n, a.out)
        f["trials"] = {k: {kk: vv for kk, vv in v.items() if kk != "drawn_per_gev"} for k, v in results.items()}
        md += [f"## {horn.upper()}: {f['train_rows']} train rows, {f['valid_rows']} valid rows", "",
               f"- train cell counts equal the frozen study counts: {f['counts_equal_frozen']}",
               f"- sampler A validation weights, column 0 = rate / mean_valid(rate) exactly: {f['valid_matched_exact']}",
               f"- column 1 = r08's PerSampleFlatWeights refitted on the train rows, exactly: {f['valid_r08_exact']}", "",
               report.table(["trial", "draws/epoch", "most expected draws of one event", "most drawn, epochs 0/1/2",
                             "distinct events drawn", "S1/S2/S3 shares", "matched valid ESS", "max |pull|",
                             "chi2/ndof"], rows), ""]
        del train, valid
    md += [f"Initial model weights unchanged with the sampler on (smoke file, seed 1): {same}", "",
           "**Result: " + ("all checks pass.**" if not fails else "FAIL**\n\n" + "\n".join(f"- {x}" for x in fails))]
    facts["fails"] = fails
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    report.write_json(os.path.join(a.out, "summary.json"), facts, sidecar=True)
    report.write_json(os.path.join(a.out, "provenance.json"), dict(
        script=os.path.relpath(os.path.abspath(__file__), REPO), code=code_version(),
        code_hashes=code_hashes(os.path.abspath(__file__), os.path.join(REPO, "transformer_ee/utils/sampler.py"),
                                os.path.join(REPO, "transformer_ee/dataloader/load.py"),
                                os.path.join(REPO, "transformer_ee/dataloader/pl_dataset.py")),
        command=" ".join([sys.executable] + sys.argv),
        inputs={h: dict(r08_config=R08.format(h), r08_config_sha256=sha256_file(R08.format(h)),
                        counts=COUNTS.format(h), counts_sha256=sha256_file(COUNTS.format(h))) for h in ("fhc", "rhc")}))
    print("\n".join(md))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
