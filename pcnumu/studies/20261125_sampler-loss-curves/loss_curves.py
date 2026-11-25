#!/usr/bin/env python
"""Fixed-checkpoint weighted train and validation loss at every saved epoch of the four FHC sampler models.

    python -I pcnumu/studies/20261125_sampler-loss-curves/loss_curves.py \
        --out /data/nova/chow/pcnumu-analysis/studies/20261125_sampler-loss-curves

Question: for r11_sampler-A, -A-flat8, -B2n and -Ccap10, how do train and validation loss evolve over epochs when both
are measured the same way, where does validation loss reach its minimum, and does it rise while training loss keeps
falling? No training: only saved checkpoints are read; nothing is written near the runs.

Data. The four configs share every data key (checked), so the full train split and full valid split are built once
with the library's own loader, normalisation (each run's trainset_stat.json is checked equal) and Dataset.__getitem__,
materialised as tensors on the GPU, and reused for every checkpoint of every run. The training sampler loader (draws
with replacement) is not used: every event is scored exactly once per checkpoint, in file order.

Scoring. Every saved checkpoint last_model_epoch_NNNN.zip (all epochs 0..E-1) is loaded into the run's model
(create_model from input.json), put in eval mode (dropout off; the sampler configs have no noise block) and run under
torch.inference_mode in GPU batches; parameters are checked unchanged after scoring. Speed: the rows are sorted once
by prong count and each batch is cut to its longest event (on average 3.6 of 11 tokens are real; the encoder's
nested-tensor fast path is off because norm_first=True). Padded positions are masked out of attention and the model
reads only the scalar token, so this changes rounding only; at each run's first checkpoint the valid split is also
scored fully padded and the difference recorded. Losses are put back in file order. Per-event loss = the training
loss's summand sum_j c_j |pred_j - true_j| / (0.01 + |true_j|) (MAPE on trueE and trueLepE, c = 0.5, 0.5); every batch
checks that its mean, plain and weighted, equals linear_combination_loss on the same batch.

Weights (identical definition on both splits). w = the run's expected sampler draws per event per epoch: the rate
table transformer_ee.utils.sampler.fit_rates fitted on all train rows (as in training), looked up per event with
rates_of for train and valid rows. A, A-flat8, Ccap10: N draws with replacement, expected draws = rate (sum = N).
B2n: every event once (baseline) plus N extra draws with probability proportional to rate - 1, so expected draws
= 1 + (rate - 1) = rate (sum = 2N); both parts are checked. Split loss = weighted mean L = sum w l / sum w.
On train, L is the expected per-draw training loss of the fixed model; on valid it is the logged `checkpoint` loss.
SE = sqrt(sum w^2 (l - L)^2) / sum w (events independent; no seed variation). ESS = (sum w)^2 / sum w^2.
Paired differences between two epochs use per-event differences on the same events.

Logged training loss (for context, plotted): train.log's per-epoch `train_loss` (4 dp) = mean over the epoch's
batches of the unweighted batch-mean loss on sampled draws, in train mode (dropout 0.3 on) while the parameters change
during the epoch. It averages the model over epoch e, while checkpoint e is the model at the end of epoch e.

Checks: (1) recomputed valid `checkpoint`, `unweighted` and `weight_block` (historical mean of 256-row batch means
with r08 weights) against train.log's valid_full line at every epoch; (2) at the 12 checkpoints scored by
20261125_sampler-train-valid-gap, against that diagnostic's logged_check.csv and its matched train/valid losses.

Outputs (refuses an existing --out): README.md, per_epoch_losses.csv, prior_diagnostic_check.csv, summary.json
(+ .sha256), figures loss_curves_<run>.png|pdf|txt, per_event/<run>.npz (float32 per-event losses, epochs x rows, file
order, with the rates), timing.json, provenance.json.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from pcnumu.core import epochs as ep_mod  # noqa: E402
from pcnumu.core import report, style  # noqa: E402
from pcnumu.core.data import GIT, ID_COLUMNS, code_hashes, code_version, parse_losses, sha256_file  # noqa: E402

R11 = "/data/nova/chow/pcnumu-runs/r11"
RUNS = ["r11_sampler-A", "r11_sampler-A-flat8", "r11_sampler-B2n", "r11_sampler-Ccap10"]
TEST_FP = "20be926adaf557259fb74d05552e3337fc94c04fd2e813b6f29850afc9b43118"  # frozen FHC test fingerprint
PRIOR = "/data/nova/chow/pcnumu-analysis/studies/20261125_sampler-train-valid-gap"
OFFICIAL = "smoothed"
HIST_VALID_BATCH = 256
SAME_KEYS = ["data_path", "dataframe_type", "split_column", "vector", "scalar", "target", "max_num_prongs", "weight",
             "loss", "batch_size_valid"]
TOL_LOGGED = 1e-6  # relative; the earlier diagnostic reproduced to 1.1e-7


# ---------------------------------------------------------------- inputs
def resolve_run(name):
    run_dir = os.path.join(R11, name, "fhc")
    picks = json.load(open(os.path.join(run_dir, "picks", "picks.json")))
    model_dir = picks["model_dir"]
    sc = json.load(open(os.path.join(run_dir, "picks", f"scorecard_{OFFICIAL}", "scorecard.json")))
    if sc["run_dir"] != run_dir or picks["test_fingerprint"] != TEST_FP:
        sys.exit(f"{name}: scorecard run_dir or test fingerprint does not match")
    cfg = json.load(open(os.path.join(model_dir, "input.json")))
    if cfg != json.load(open(os.path.join(run_dir, "effective_config.json"))):
        sys.exit(f"{name}: model input.json differs from effective_config.json")
    if "noise" in cfg or "subsample" in cfg or not cfg.get("sampler"):
        sys.exit(f"{name}: expected a sampler config without noise or subsample")
    n_ep = picks["epochs"]
    meta = json.load(open(os.path.join(model_dir, "checkpoint_metadata.json")))
    want = [f"last_model_epoch_{e:04d}.zip" for e in range(n_ep)]
    if meta["retained_last_model_epoch_checkpoints"] != want or not all(
            os.path.isfile(os.path.join(model_dir, f)) for f in want):
        sys.exit(f"{name}: not every epoch's checkpoint is saved")
    rows, ep_lines, done = ep_mod.parse_log(os.path.join(run_dir, "train.log"))
    if not done or [r[0] for r in rows] != list(range(n_ep)) or ep_lines != list(range(n_ep)):
        sys.exit(f"{name}: train.log incomplete")
    logged = {r[0]: dict(checkpoint=r[1], weight_block=r[2], unweighted=r[3]) for r in rows}
    tl, n_sessions = parse_losses(os.path.join(run_dir, "train.log"))
    if n_sessions != 1 or [t[0] for t in tl] != list(range(n_ep)):
        sys.exit(f"{name}: expected one training session with every epoch's train_loss line")
    for e, tr, va in tl:
        logged[e]["train_loss_printed"], logged[e]["valid_loss_printed"] = tr, va
    sel = picks["picks"][OFFICIAL]["epoch"]
    if os.path.realpath(os.path.join(run_dir, "picks", f"picked_{OFFICIAL}", f"last_model_epoch_{sel:04d}.zip")) != \
            os.path.realpath(os.path.join(model_dir, f"last_model_epoch_{sel:04d}.zip")):
        sys.exit(f"{name}: picked_{OFFICIAL} does not link to epoch {sel}")
    files = {f: os.path.join(model_dir, f) for f in ["input.json", "trainset_stat.json", "checkpoint_metadata.json",
                                                      "draw_counts.npz"] + want}
    files.update({"effective_config.json": os.path.join(run_dir, "effective_config.json"),
                  "train.log": os.path.join(run_dir, "train.log"),
                  "picks.json": os.path.join(run_dir, "picks", "picks.json")})
    return dict(name=name, short=name.replace("r11_sampler-", ""), run_dir=run_dir, model_dir=model_dir, cfg=cfg,
                epochs=n_ep, selected=sel, raw_pick=picks["picks"]["raw"]["epoch"], logged=logged, files=files)


def fingerprint(df):
    cols = [c for c in ID_COLUMNS if c in df.columns] + ["sample"]
    return hashlib.sha256(df.select(cols).write_csv().encode()).hexdigest(), cols


# ---------------------------------------------------------------- data, once
def materialise(runs, max_rows, workers, timing):
    """Both splits as tensors, built once with the library's own Dataset.__getitem__ (normalised, padded, masked)."""
    import polars as pl  # pylint: disable=C0415
    import torch  # pylint: disable=C0415
    from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # pylint: disable=C0415

    t0 = time.time()
    trainloader, validloader, _, stat = get_train_valid_test_dataloader(runs[0]["cfg"])
    timing["load_and_normalise_s"] = time.time() - t0
    for r in runs:  # same normalisation as every run trained with
        saved = json.load(open(r["files"]["trainset_stat.json"]))
        if set(saved) != set(stat) or any(not np.allclose(saved[k], stat[k], rtol=1e-12, atol=0) for k in stat):
            sys.exit(f"{r['name']}: recomputed train statistics differ from trainset_stat.json")
    t0 = time.time()
    data, meta = {}, {}
    for split, d in (("train", trainloader.dataset), ("valid", validloader.dataset)):
        d.use_cache = False
        n = min(len(d), max_rows) if max_rows else len(d)
        sub = torch.utils.data.Subset(d, range(n))
        loader = torch.utils.data.DataLoader(sub, batch_size=4096, shuffle=False, num_workers=workers)
        parts = [[] for _ in range(5)]
        for b, bt in enumerate(loader):
            for p, x in zip(parts, bt):
                p.append(x)
            if b % 100 == 0:
                print(f"materialise {split} {b * 4096}/{n} {time.time() - t0:.0f}s", flush=True)
        vec, sca, msk, tgt, wgt = (torch.cat(p) for p in parts)
        df = d.df.head(n)
        y = df["trueE"].cast(pl.Float64).to_numpy()
        if not np.allclose(tgt[:, 0].numpy(), y, rtol=1e-6, atol=1e-6):
            sys.exit(f"{split}: materialised targets are not in dataframe row order")
        data[split] = dict(vec=vec, sca=sca, msk=msk, tgt=tgt, wgt=wgt.reshape(n, -1))
        fp, cols = fingerprint(d.df)
        meta[split] = dict(y=y, smp=df["sample"].to_numpy().astype(np.int64), fingerprint=fp,
                           fingerprint_columns=cols, rows_total=d.df.height, rows_scored=n)
    meta["r08_weighter"] = validloader.dataset.weighter
    timing["materialise_s"] = time.time() - t0
    return data, meta


# ---------------------------------------------------------------- scoring
def per_event_loss(out, tgt, kw):
    """The summand of linear_combination_loss (MAPE only, as in all four configs)."""
    import torch  # pylint: disable=C0415
    tot = torch.zeros(out.shape[0], dtype=out.dtype, device=out.device)
    for j, (name, c) in enumerate(zip(kw["base_loss_names"], kw["coefficients"])):
        if name != "mean absolute percentage error":
            raise ValueError(f"per-event loss only written for MAPE, got {name}")
        tot = tot + c * torch.abs(out[:, j] - tgt[:, j]) / (0.01 + torch.abs(tgt[:, j]))
    return tot


def score_run(r, gpu, batch, epochs, timing):
    """{split: (n_epochs, n_rows) float64 per-event losses}, one pass per checkpoint over the GPU tensors."""
    import torch  # pylint: disable=C0415
    from transformer_ee.model import create_model  # pylint: disable=C0415
    from transformer_ee.train.loss import linear_combination_loss  # pylint: disable=C0415

    kw = r["cfg"]["loss"]["kwargs"]
    device = gpu["train"]["vec"].device
    net = create_model(r["cfg"]).to(device)
    if not r["cfg"]["model"]["kwargs"].get("scalar_as_token"):
        sys.exit("padding trim relies on the scalar-token pooling (output = token 0)")
    out_l = {s: np.empty((len(epochs), len(gpu[s]["tgt"])), dtype=np.float64) for s in gpu}
    worst, per_ckpt, trim_check = 0.0, [], {}
    for i, e in enumerate(epochs):
        t0 = time.time()
        net.load_state_dict(torch.load(r["files"][f"last_model_epoch_{e:04d}.zip"], map_location="cpu",
                                       weights_only=True))
        net.eval()
        if any(m.training for m in net.modules()):
            sys.exit("a module is still in training mode")
        before = torch.cat([p.detach().flatten() for p in net.parameters()]).clone()
        with torch.inference_mode():
            for split, g in gpu.items():
                # rows are sorted by prong count (g["order"]); each batch is cut to its longest event. Padded
                # positions are masked out of attention and the output is token 0, so this only changes rounding.
                n = len(g["tgt"])
                buf = torch.empty(n, dtype=torch.float32, device=device)
                for a in range(0, n, batch):
                    L = max(int(g["ntok"][a:a + batch].max()), 1)
                    vec, sca, msk, tgt = g["vec"][a:a + batch, :L], g["sca"][a:a + batch], \
                        g["msk"][a:a + batch, :L], g["tgt"][a:a + batch]
                    if not bool(g["msk"][a:a + batch, L:].all()):
                        sys.exit("trimmed positions are not all padding")
                    out = net.forward(vec, sca, msk)
                    pe = per_event_loss(out, tgt, kw)
                    ws = [torch.ones((len(tgt), 1), device=device)]
                    if split == "valid":
                        ws.append(g["wgt"][a:a + batch, 0:1])  # the loader's matched weight (run 0's)
                    for w in ws:  # the summand reproduces the library's batch loss
                        ref = float(linear_combination_loss(out, tgt, weight=w, **kw))
                        got = float(torch.mean(pe * torch.squeeze(w, 1)))
                        rel = abs(got - ref) / max(abs(ref), 1e-12)
                        worst = max(worst, rel)
                        if rel > 1e-5:
                            sys.exit(f"per-event loss mismatch {got} vs {ref}: {r['name']} ep {e} {split} row {a}")
                    buf[a:a + len(tgt)] = pe
                if i == 0 and split == "valid":  # first checkpoint: the full-padding pass, for comparison
                    ref = torch.empty(n, dtype=torch.float32, device=device)
                    for a in range(0, n, batch):
                        ref[a:a + batch] = per_event_loss(net.forward(g["vec"][a:a + batch], g["sca"][a:a + batch],
                                                                      g["msk"][a:a + batch]), g["tgt"][a:a + batch], kw)
                    w = g["wgt"][:, 0]
                    trim_check = dict(epoch=e, max_abs_per_event=float((buf - ref).abs().max()),
                                      max_rel_per_event=float(((buf - ref).abs() / ref.abs().clamp_min(1e-6)).max()),
                                      rel_weighted_mean=float(((w * buf).double().sum() - (w * ref).double().sum())
                                                              / (w * ref).double().sum()))
                    print("trim check", trim_check, flush=True)
                unsorted = torch.empty_like(buf)
                unsorted[g["order"]] = buf  # back to file order
                out_l[split][i] = unsorted.double().cpu().numpy()
        after = torch.cat([p.detach().flatten() for p in net.parameters()])
        if not torch.equal(before, after):
            sys.exit(f"{r['name']} ep {e}: parameters changed during scoring")
        torch.cuda.synchronize()
        per_ckpt.append(time.time() - t0)
        print(f"{r['short']} epoch {e}: {per_ckpt[-1]:.1f}s", flush=True)
    timing["per_checkpoint_s"][r["name"]] = per_ckpt
    return out_l, worst, trim_check


# ---------------------------------------------------------------- statistics
def wmean(l, w):
    sw = w.sum()
    L = float((w * l).sum() / sw)
    return dict(L=L, se=float(np.sqrt((w ** 2 * (l - L) ** 2).sum()) / sw), ess=float(sw ** 2 / (w ** 2).sum()))


def hist_reducer(l, w):
    nb = int(np.ceil(len(l) / HIST_VALID_BATCH))
    return float(np.mean([np.mean(w[i * HIST_VALID_BATCH:(i + 1) * HIST_VALID_BATCH] *
                                  l[i * HIST_VALID_BATCH:(i + 1) * HIST_VALID_BATCH]) for i in range(nb)]))


def rates_for(r, meta, full):
    """Expected draws per event per epoch on train and valid rows, with the sampler checks."""
    from transformer_ee.utils import sampler as smp  # pylint: disable=C0415
    scfg = r["cfg"]["sampler"]
    dc = np.load(r["files"]["draw_counts.npz"])
    yt, st, yv, sv = meta["train"]["y"], meta["train"]["smp"], meta["valid"]["y"], meta["valid"]["smp"]
    if full and not (np.array_equal(dc["trueE"], yt) and np.array_equal(dc["sample"], st)):
        sys.exit(f"{r['name']}: draw_counts rows are not the train rows in the same order")
    table = smp.fit_rates(dc["trueE"], dc["sample"], scfg)  # fitted on ALL train rows, as in training
    rt_all = smp.rates_of(table, dc["trueE"], dc["sample"])
    N = len(rt_all)
    chk = dict(method=scfg["method"], n_train_rows=N, expected_draws_total=float(rt_all.sum()),
               draws_per_epoch_realised=int(dc["counts"][0].sum()))
    if scfg["method"] == "B2n":
        extra = rt_all - 1.0
        chk.update(min_rate=float(rt_all.min()), expected_baseline_total=float(N), expected_extra_total=float(extra.sum()))
        # BalancedSampler: arange(N) once + multinomial(rate - 1, N, replacement): expected extra = N (r-1) / sum(r-1)
        exp_draws = 1.0 + N * extra / extra.sum()
        if rt_all.min() < 1 - 1e-9 or not np.allclose(rt_all.sum(), 2 * N, rtol=1e-6) or \
                not np.allclose(exp_draws, rt_all, rtol=1e-6):
            sys.exit(f"{r['name']}: B2n rates are not baseline 1 + expected extra draws")
        chk["max_rel_dev_rate_vs_baseline_plus_extra"] = float(np.max(np.abs(exp_draws / rt_all - 1)))
        if not chk["draws_per_epoch_realised"] == 2 * N:
            sys.exit(f"{r['name']}: realised draws per epoch are not 2N")
    else:
        exp_draws = N * rt_all / rt_all.sum()
        if not np.allclose(rt_all.sum(), N, rtol=1e-6) or not np.allclose(exp_draws, rt_all, rtol=1e-6):
            sys.exit(f"{r['name']}: rates are not the expected draws of N with-replacement draws")
        if not chk["draws_per_epoch_realised"] == N:
            sys.exit(f"{r['name']}: realised draws per epoch are not N")
    # realised draws (all epochs) per sampler cell vs expected
    cells = (smp._labels(dc["sample"]) - 1) * smp.NC + smp._cells(dc["trueE"])  # pylint: disable=W0212
    cnt = dc["counts"].astype(np.float64).mean(0)
    dev = [abs(cnt[cells == b].mean() / rt_all[cells == b].mean() - 1) for b in np.unique(cells)
           if rt_all[cells == b].mean() * (cells == b).sum() * len(dc["counts"]) > 1000]
    chk["max_rel_dev_realised_vs_expected_cells_with_1000_draws"] = float(max(dev))
    rt, rv = smp.rates_of(table, yt, st), smp.rates_of(table, yv, sv)
    chk["valid_rows_with_zero_rate"] = int((rv == 0).sum())
    return rt, rv, smp.matched_weights(table, yv, sv), chk


def after_min_trend(x):
    """Least-squares slope per epoch."""
    e = np.arange(len(x), dtype=np.float64)
    return float(np.polyfit(e, x, 1)[0]) if len(x) >= 2 else float("nan")


# ---------------------------------------------------------------- figure
def fig_run(out, r, rows, n_valid, ess_med):
    ep = np.array([x["epoch"] for x in rows])
    lt = np.array([x["logged_train_loss"] for x in rows])
    ft, fts = np.array([x["fixed_train"] for x in rows]), np.array([x["fixed_train_se"] for x in rows])
    fv, fvs = np.array([x["fixed_valid"] for x in rows]), np.array([x["fixed_valid_se"] for x in rows])
    fig, ax = style.figure(size=(7.2, 5.0))
    ax.plot(ep, lt, color=style.MUTED, ls="--", marker="o", ms=3, mfc="white",
            label="Logged training loss (during training, dropout on)")
    ax.fill_between(ep, ft - fts, ft + fts, color=style.SERIES[1]["color"], alpha=0.25, lw=0)
    ax.plot(ep, ft, color=style.SERIES[1]["color"], ls="-", marker="s", ms=3,
            label="Fixed-checkpoint weighted training loss (dropout off)")
    ax.fill_between(ep, fv - fvs, fv + fvs, color=style.SERIES[2]["color"], alpha=0.25, lw=0)
    ax.plot(ep, fv, color=style.SERIES[2]["color"], ls="-", marker="^", ms=3,
            label="Fixed-checkpoint weighted validation loss (dropout off)")
    s = r["selected"]
    if s in ep:  # always true in a full run
        ax.axvline(s, color=style.INK, ls=":", lw=1.2)
        ax.plot([s], [fv[ep == s][0]], marker="*", ms=14, color=style.SERIES[2]["color"], mec=style.INK, ls="none",
                label=f"Selected checkpoint (epoch {s})")
    style.labels(ax, "Epoch", "Weighted mean loss")
    ax.set_xlim(-0.5, ep[-1] + 0.5)
    from matplotlib.ticker import MaxNLocator  # pylint: disable=C0415
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style.tag(ax, f"FHC · sampler {r['short']}", loc="upper right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.36)
    imin = int(np.argmin(fv))
    cap = (f"{r['name']} (FHC), every saved checkpoint (epochs 0-{ep[-1]}). Loss = 0.5 MAPE(trueE) + 0.5 "
           f"MAPE(trueLepE) per event. Dashed grey: the per-epoch train_loss printed in train.log, measured during "
           f"training in train mode (dropout 0.3 on) on that epoch's sampled draws while the parameters were still "
           f"changing (mean of batch means, 4 decimals). Blue and red: evaluated afterwards with each checkpoint fixed "
           f"and dropout off, on every event of the full train split ({len(r['_rt'])} events) and the full valid "
           f"split ({n_valid} events) once, each event weighted by the run's expected sampler draws per epoch "
           f"({'1 baseline + expected extra draws' if r['cfg']['sampler']['method'] == 'B2n' else 'expected draws'}); "
           f"same weighted-mean formula on both splits; bands = statistical SE of the weighted mean (events "
           f"independent, no training-seed variation; validation effective sample size about {ess_med:.0f}). The red "
           f"curve equals the logged matched validation loss used for checkpoint selection. Star and dotted line: the "
           f"selected checkpoint (lowest 5-epoch centred moving average of matched validation loss, epoch {s}); the "
           f"lowest single-epoch fixed validation loss is at epoch {ep[imin]}. Matched losses weight a different "
           f"population in each trial: do not compare values or curves across trials or with r08.")
    style.save(fig, out, f"loss_curves_{r['short']}", caption=cap)


# ---------------------------------------------------------------- main
def fmt(v, d=4):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def main():  # pylint: disable=R0912, R0914, R0915
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-rows", type=int, default=0, help="development only: first N rows of each split")
    ap.add_argument("--max-epochs", type=int, default=0, help="development only: first N checkpoints of each run")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=False)  # refuses an existing folder
    open(os.path.join(out, "INCOMPLETE"), "w").write("run in progress or failed\n")
    t_start = time.time()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    version = code_version()
    git = GIT if os.path.exists(GIT) else "git"
    status = subprocess.run([git, "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout
    full = not (a.max_rows or a.max_epochs)
    timing = {"per_checkpoint_s": {}}

    runs = [resolve_run(n) for n in a.runs]
    for r in runs[1:]:
        for k in SAME_KEYS:
            if r["cfg"].get(k) != runs[0]["cfg"].get(k):
                sys.exit(f"{r['name']}: config key {k} differs from {runs[0]['name']}; one data pass is not valid")
        if {k: v for k, v in r["cfg"]["model"].items() if k != "epochs"} != \
                {k: v for k, v in runs[0]["cfg"]["model"].items() if k != "epochs"}:
            sys.exit(f"{r['name']}: model block differs")
    if runs[0]["cfg"]["batch_size_valid"] != HIST_VALID_BATCH:
        sys.exit("batch_size_valid is not 256")

    import torch  # pylint: disable=C0415
    from transformer_ee.utils import get_gpu  # pylint: disable=C0415
    data, meta = materialise(runs, a.max_rows, a.workers, timing)
    device = get_gpu()
    t0 = time.time()
    gpu = {}
    for s, d in data.items():  # sorted by prong count once, so each batch can drop its all-padding positions
        ntok = (~d["msk"]).sum(1)
        order = torch.argsort(ntok, stable=True)
        gpu[s] = {k: v[order].to(device) for k, v in d.items()}
        gpu[s]["ntok"], gpu[s]["order"] = ntok[order].to(device), order.to(device)
    del data
    timing["to_gpu_s"] = time.time() - t0
    yv, sv = meta["valid"]["y"], meta["valid"]["smp"]
    w08v = meta["r08_weighter"].getweight(yv, sv)
    loader_wv = np.empty(gpu["valid"]["wgt"].shape, dtype=np.float32)  # the loader's valid weights, file order
    loader_wv[gpu["valid"]["order"].cpu().numpy()] = gpu["valid"]["wgt"].cpu().numpy()
    if not np.allclose(w08v, loader_wv[:, 1], rtol=1e-6):
        sys.exit("r08 weights differ from the valid loader's weight_block column")

    style.use()
    rows, checks, rate_checks, findings = [], {}, {}, {}
    os.makedirs(os.path.join(out, "per_event"))
    t_score = time.time()
    for r in runs:
        rt, rv, mw, chk = rates_for(r, meta, full)
        rate_checks[r["name"]] = chk
        lw = loader_wv[:, 0]
        if r is runs[0] and not (np.array_equal(mw, lw) if a.max_rows == 0 else  # dev: both rescaled to mean 1
                                 np.allclose(mw / mw.mean(), lw / lw.mean(), rtol=1e-5)):
            sys.exit("matched weights differ from the loader's")
        r["_rt"] = rt
        epochs = list(range(r["epochs"] if not a.max_epochs else min(a.max_epochs, r["epochs"])))
        L, worst, trim = score_run(r, gpu, a.batch, epochs, timing)
        checks[f"{r['name']}_per_event_vs_library_worst_rel"] = worst
        checks[f"{r['name']}_trimmed_vs_padded_valid"] = trim
        np.savez(os.path.join(out, "per_event", f"{r['short']}.npz"), epochs=np.array(epochs),
                 train=L["train"].astype(np.float32), valid=L["valid"].astype(np.float32), train_rate=rt,
                 valid_rate=rv, train_trueE=meta["train"]["y"], train_sample=meta["train"]["smp"], valid_trueE=yv,
                 valid_sample=sv)
        rrows = []
        for i, e in enumerate(epochs):
            lt_, lv_ = L["train"][i], L["valid"][i]
            st_, sv_ = wmean(lt_, rt), wmean(lv_, rv)
            lg = r["logged"][e]
            rec = dict(checkpoint=sv_["L"], unweighted=float(lv_.mean()), weight_block=hist_reducer(lv_, w08v))
            row = dict(run=r["name"], epoch=e, selected=e == r["selected"],
                       logged_train_loss=lg["train_loss_printed"],
                       fixed_train=st_["L"], fixed_train_se=st_["se"], fixed_train_ess=st_["ess"],
                       fixed_valid=sv_["L"], fixed_valid_se=sv_["se"], fixed_valid_ess=sv_["ess"],
                       gap=sv_["L"] - st_["L"], se_gap=float(np.hypot(st_["se"], sv_["se"])),
                       fixed_train_unweighted=float(lt_.mean()), fixed_valid_unweighted=rec["unweighted"])
            for q in ("checkpoint", "unweighted", "weight_block"):
                row[f"logged_valid_{q}"] = lg[q]
                row[f"recomputed_valid_{q}"] = rec[q]
                row[f"rel_diff_{q}"] = (rec[q] - lg[q]) / lg[q]
            row["score_seconds"] = timing["per_checkpoint_s"][r["name"]][i]
            rrows.append(row)
        rows += rrows
        # ---- where does validation reach its minimum, and what happens after
        fv = [x["fixed_valid"] for x in rrows]
        ft = [x["fixed_train"] for x in rrows]
        imin = int(np.argmin(fv))
        last = len(fv) - 1
        sm_e, sm_v = ep_mod.smoothed(fv)
        dv = wmean(L["valid"][last] - L["valid"][imin], rv)
        dt = wmean(L["train"][last] - L["train"][imin], rt)
        post = slice(imin, last + 1)
        ftd = np.diff(ft)
        findings[r["name"]] = dict(
            epochs=len(fv), selected_epoch=r["selected"], fixed_valid_at_selected=fv[epochs.index(r["selected"])]
            if r["selected"] in epochs else None,
            min_valid_epoch=epochs[imin], min_valid=fv[imin], min_valid_se=rrows[imin]["fixed_valid_se"],
            smoothed_min_epoch=sm_e, smoothed_min_value=sm_v, smoothed_equals_selected=sm_e == r["selected"],
            last_epoch=epochs[last], valid_last=fv[last], train_at_min_valid=ft[imin], train_last=ft[last],
            valid_rise_min_to_last=dv["L"], valid_rise_se=dv["se"], valid_rise_z=dv["L"] / dv["se"] if dv["se"] else None,
            train_change_min_to_last=dt["L"], train_change_se=dt["se"],
            valid_slope_after_min_per_epoch=after_min_trend(np.array(fv[post])),
            train_slope_after_min_per_epoch=after_min_trend(np.array(ft[post])),
            train_epochs_falling_after_min=int((ftd[imin:] < 0).sum()), train_steps_after_min=int(len(ftd[imin:])),
            train_epochs_falling_total=int((ftd < 0).sum()), train_steps_total=int(len(ftd)),
            min_fixed_train_epoch=epochs[int(np.argmin(ft))],
            gap_at_selected=rrows[epochs.index(r["selected"])]["gap"] if r["selected"] in epochs else None,
            gap_last=rrows[last]["gap"], valid_ess_median=float(np.median([x["fixed_valid_ess"] for x in rrows])))
        fig_run(out, r, rrows, len(yv), findings[r["name"]]["valid_ess_median"])
        del L
    timing["scoring_total_s"] = time.time() - t_score

    # ---- checks against train.log and the earlier diagnostic
    max_rel = {q: max(abs(x[f"rel_diff_{q}"]) for x in rows) for q in ("checkpoint", "unweighted", "weight_block")}
    checks["max_abs_rel_diff_vs_train_log_all_epochs"] = max_rel
    checks["logged_reproduced_within_tol"] = bool(full and all(v <= TOL_LOGGED for v in max_rel.values()))
    prior_rows = []
    pl_ = list(csv.DictReader(open(os.path.join(PRIOR, "logged_check.csv"))))
    ps_ = list(csv.DictReader(open(os.path.join(PRIOR, "summary.csv"))))
    for p in pl_:
        if p["quantity"] not in ("checkpoint", "unweighted", "weight_block"):
            continue
        mine = [x for x in rows if x["run"] == p["run"] and x["epoch"] == int(p["epoch"])]
        if not mine:
            continue
        m = mine[0]
        prior_rows.append(dict(run=p["run"], prior_rule=p["rule"], epoch=int(p["epoch"]), quantity=f"valid {p['quantity']}",
                               train_log=float(p["logged"]), prior_recomputed=float(p["recomputed"]),
                               this_study=m[f"recomputed_valid_{p['quantity']}"],
                               rel_vs_train_log=m[f"rel_diff_{p['quantity']}"],
                               rel_vs_prior=(m[f"recomputed_valid_{p['quantity']}"] - float(p["recomputed"])) /
                               float(p["recomputed"])))
    for p in ps_:
        if p["weighting"] != "matched":
            continue
        mine = [x for x in rows if x["run"] == p["run"] and x["epoch"] == int(p["epoch"])]
        if not mine:
            continue
        m = mine[0]
        for sp, key in (("train", "fixed_train"), ("valid", "fixed_valid")):
            prior_rows.append(dict(run=p["run"], prior_rule=p["rule"], epoch=int(p["epoch"]),
                                   quantity=f"matched {sp} (weighted mean)", train_log=None,
                                   prior_recomputed=float(p[f"L_{sp}"]), this_study=m[key], rel_vs_train_log=None,
                                   rel_vs_prior=(m[key] - float(p[f"L_{sp}"])) / float(p[f"L_{sp}"])))
    checks["prior_checkpoints_compared"] = len({(x["run"], x["epoch"]) for x in prior_rows})
    checks["prior_max_abs_rel_vs_prior"] = max((abs(x["rel_vs_prior"]) for x in prior_rows), default=None)
    checks["prior_max_abs_rel_vs_train_log"] = max((abs(x["rel_vs_train_log"]) for x in prior_rows
                                                    if x["rel_vs_train_log"] is not None), default=None)
    checks["prior_reproduced_within_tol"] = bool(full and prior_rows and checks["prior_max_abs_rel_vs_prior"] <= TOL_LOGGED
                                                 and checks["prior_max_abs_rel_vs_train_log"] <= TOL_LOGGED)

    # ---- tables
    def wcsv(name, rs):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    wcsv("per_epoch_losses.csv", rows)
    if prior_rows:
        wcsv("prior_diagnostic_check.csv", prior_rows)
    timing["total_s"] = time.time() - t_start
    timing["checkpoints_scored"] = sum(len(v) for v in timing["per_checkpoint_s"].values())
    timing["events_per_checkpoint"] = {s: int(len(gpu[s]["tgt"])) for s in gpu}
    timing["batch"] = a.batch
    report.write_json(os.path.join(out, "timing.json"), timing)
    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v  # noqa: E731
    report.write_json(os.path.join(out, "summary.json"),
                      dict(findings={k: {kk: clean(vv) for kk, vv in v.items()} for k, v in findings.items()},
                           checks=checks, rate_checks=rate_checks, development_subset=not full,
                           tol_logged=TOL_LOGGED), sidecar=True)

    # ---- README
    ok = checks["logged_reproduced_within_tol"] and checks["prior_reproduced_within_tol"]
    md = ["# Fixed-checkpoint loss curves, FHC balanced-sampler models (r11)", "",
          f"Made by `pcnumu/studies/20261125_sampler-loss-curves/loss_curves.py` at commit `{version['commit']}` "
          f"(tracked files dirty: {version['dirty']}); command, hashes and runtime in `provenance.json` / "
          f"`timing.json`.", "",
          "" if full else "**DEVELOPMENT SUBSET (--max-rows / --max-epochs): numbers are not valid.**", "",
          "" if ok else "**A REPRODUCTION CHECK IS OUTSIDE TOLERANCE: see section 3.**", "",
          "## What these curves are", "",
          "These are **fixed-checkpoint evaluations**: each saved checkpoint was loaded afterwards, frozen, put in eval "
          "mode (dropout off) and scored once on every event of the full train and valid splits. Both splits use the "
          "same weights (the run's expected sampler draws per event per epoch) and the same weighted mean. The "
          "**logged training loss** in `train.log` is different: it was measured during training, in train mode "
          "(dropout on), on that epoch's sampled draws, while the parameters changed batch by batch, so it is not on "
          "the same footing as the two fixed-checkpoint curves.", "",
          "Matched losses weight a different population in each trial: do not compare values or curves across "
          "trials or with r08. A-flat8's matched validation rests on about 1,100 effective events.", "",
          "## Method", "", "```", __doc__.split("Outputs (")[0].strip(), "```", "",
          "## 1. Where validation reaches its minimum, and what happens after", "",
          report.table(["run", "epochs", "selected", "valid min epoch", "valid min ± SE", "valid last",
                        "valid rise min→last ± SE (z)", "train at min → last", "train change ± SE",
                        "train falling steps after min", "gap at selected", "gap last"],
                       [[k.replace("r11_sampler-", ""), f["epochs"], f["selected_epoch"], f["min_valid_epoch"],
                         f"{f['min_valid']:.4f} ± {f['min_valid_se']:.4f}", fmt(f["valid_last"]),
                         f"{f['valid_rise_min_to_last']:+.4f} ± {f['valid_rise_se']:.4f} "
                         f"({'—' if f['valid_rise_z'] is None else format(f['valid_rise_z'], '+.1f')})",
                         f"{f['train_at_min_valid']:.4f} → {f['train_last']:.4f}",
                         f"{f['train_change_min_to_last']:+.4f} ± {f['train_change_se']:.4f}",
                         f"{f['train_epochs_falling_after_min']}/{f['train_steps_after_min']}",
                         f"{f['gap_at_selected']:+.4f}" if f["gap_at_selected"] is not None else "—",
                         f"{f['gap_last']:+.4f}"] for k, f in findings.items()]), "",
          "Rise/change SEs are paired (same events, per-event differences). Statistical only: no seed variation.", "",
          "## 2. Per-epoch losses", ""]
    for r in runs:
        md += [f"**{r['name']}**", "",
               report.table(["epoch", "logged train (dropout on)", "fixed train ± SE", "fixed valid ± SE", "gap",
                             "valid ESS", "logged valid (checkpoint)", "rel diff", "s"],
                            [[f"{x['epoch']}{' *' if x['selected'] else ''}", fmt(x["logged_train_loss"]),
                              f"{x['fixed_train']:.4f} ± {x['fixed_train_se']:.4f}",
                              f"{x['fixed_valid']:.4f} ± {x['fixed_valid_se']:.4f}", f"{x['gap']:+.4f}",
                              f"{x['fixed_valid_ess']:.0f}", fmt(x["logged_valid_checkpoint"], 6),
                              f"{x['rel_diff_checkpoint']:+.1e}", f"{x['score_seconds']:.0f}"]
                             for x in rows if x["run"] == r["name"]]), "",
               f"![loss curves](loss_curves_{r['short']}.png)", ""]
    md += ["`*` = selected checkpoint (official smoothed pick).", "",
           "## 3. Reproduction checks", "",
           f"Against `train.log` valid_full at every epoch (max |rel. diff|): " +
           ", ".join(f"{q} {v:.1e}" for q, v in max_rel.items()) + f" (tolerance {TOL_LOGGED:g}).", "",
           f"Against the 12 checkpoints of `{PRIOR}`:", "",
           report.table(["run", "pick", "epoch", "quantity", "train.log", "prior recomputed", "this study",
                         "rel vs train.log", "rel vs prior"],
                        [[x["run"].replace("r11_sampler-", ""), x["prior_rule"], x["epoch"], x["quantity"],
                          fmt(x["train_log"], 7), fmt(x["prior_recomputed"], 7), fmt(x["this_study"], 7),
                          "—" if x["rel_vs_train_log"] is None else f"{x['rel_vs_train_log']:+.1e}",
                          f"{x['rel_vs_prior']:+.1e}"] for x in prior_rows]) if prior_rows else "(none)", "",
           "Per-event loss vs library `linear_combination_loss`, worst batch: " +
           ", ".join(f"{k.split('_per')[0].replace('r11_sampler-', '')} {v:.1e}" for k, v in checks.items()
                     if k.endswith("worst_rel")), "",
           "## 4. Sampler weights", "", "```", json.dumps(rate_checks, indent=1), "```", "",
           "## 5. Runtime", "",
           f"Load + normalise {timing['load_and_normalise_s']:.0f} s, materialise both splits once "
           f"{timing['materialise_s']:.0f} s, copy to GPU {timing['to_gpu_s']:.0f} s, score "
           f"{timing['checkpoints_scored']} checkpoints {timing['scoring_total_s']:.0f} s "
           f"({timing['scoring_total_s'] / max(timing['checkpoints_scored'], 1):.1f} s each, "
           f"{sum(timing['events_per_checkpoint'].values())} events per checkpoint, batch {a.batch}); total "
           f"{timing['total_s'] / 60:.1f} min.", ""]
    open(os.path.join(out, "README.md"), "w").write("\n".join(md))

    # ---- provenance
    t0 = time.time()
    inputs = {r["name"]: {k: dict(path=p, sha256=sha256_file(p)) for k, p in r["files"].items()} for r in runs}
    data_path = runs[0]["cfg"]["data_path"]
    manifest = data_path.replace(".csv", ".manifest.json")
    prior_files = {f: dict(path=os.path.join(PRIOR, f), sha256=sha256_file(os.path.join(PRIOR, f)))
                   for f in ("logged_check.csv", "summary.csv", "provenance.json")}
    prov = dict(script=os.path.relpath(os.path.abspath(__file__), REPO),
                command=" ".join([sys.executable, "-I"] + [os.path.relpath(os.path.abspath(sys.argv[0]), REPO)] +
                                 sys.argv[1:]),
                cwd=os.getcwd(), code=version, git_status_porcelain=status, code_hashes=code_hashes(__file__),
                started=started, finished=datetime.datetime.now().isoformat(timespec="seconds"),
                host=socket.gethostname(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                inputs=inputs, prior_diagnostic=prior_files,
                data=dict(path=data_path, sha256=sha256_file(data_path), manifest=manifest,
                          manifest_sha256=sha256_file(manifest)),
                split_fingerprints={s: dict(sha256=meta[s]["fingerprint"], columns=meta[s]["fingerprint_columns"],
                                            rows=meta[s]["rows_total"], scored=meta[s]["rows_scored"])
                                    for s in ("train", "valid")},
                test_fingerprint_checked=TEST_FP, development_subset=not full, timing=timing)
    prov["hashing_s"] = time.time() - t0
    prov["outputs"] = {os.path.relpath(os.path.join(dp, f), out): sha256_file(os.path.join(dp, f))
                       for dp, _, fs in os.walk(out) for f in sorted(fs) if f != "INCOMPLETE"}
    report.write_json(os.path.join(out, "provenance.json"), prov)
    os.remove(os.path.join(out, "INCOMPLETE"))
    print("done:", out, "checks ok" if ok else "CHECK OUTSIDE TOLERANCE")


if __name__ == "__main__":
    main()
