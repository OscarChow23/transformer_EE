#!/usr/bin/env python
"""Pick the checkpoint of a finished fixed-length run by the agreed rules, and score each pick on the test set.

    CUDA_VISIBLE_DEVICES= python -I pcnumu/eval/pick_epoch.py RUN_DIR [--out-dir DIR] [--reinfer-raw]

RUN_DIR is one horn's run folder (train.log, model_*/). For configs that log `valid_full` (sampler, log_valid_full),
plan r08-comparisons-20261119 section 3 and code plan sampler-implementation.md change 6:
  smoothed    lowest 5-epoch centred moving average of the checkpoint (matched) validation loss
  raw         first lowest checkpoint loss (best_model.zip, the training job's own predictions)
  replay_r08  r08's early-stopping rule on the r08-weighted (weight_block) loss, then its first lowest epoch to the stop
The run must have finished all model.epochs epochs and its evaluation. The model folder is only read. Each pick gets
OUT_DIR/picked_<rule>/ (result.csv, input.json, checkpoint_metadata.json with a `pick` block, the checkpoint as a link)
and OUT_DIR/scorecard_<rule>/ from pcnumu/eval/scorecard.py; OUT_DIR/picks.json lists them (default RUN_DIR/picks).
Picks other than raw are re-inferred on the test set (CPU unless a GPU is visible; keep the training GPU free).
--reinfer-raw also re-infers the raw epoch and compares it with result.csv (the smoke check of this inference path).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from pcnumu.core import data, epochs, report  # noqa: E402

OBJECTIVE = {"smoothed": "checkpoint", "raw": "checkpoint", "replay_r08": "weight_block"}


def infer(cfg, model_dir, jobs):
    """jobs = {checkpoint path: result.csv path}. Test-set predictions as MVtrainer.eval() writes them."""
    import pandas as pd  # pylint: disable=C0415
    import torch  # pylint: disable=C0415
    from transformer_ee.train.train import MVtrainer  # pylint: disable=C0415

    t = MVtrainer(cfg)  # loaders and model; the model folder already has its input.json and stats, nothing is written
    if os.path.realpath(t.save_path) != os.path.realpath(model_dir):
        sys.exit(f"config hashes to {t.save_path}, not {model_dir}")
    for ckpt, out_csv in jobs.items():
        t.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        t.net.eval()
        trueval, pred = [], []
        with torch.inference_mode():
            for batch in t.testloader:
                vec, sca, msk, tgt = [x.to(t.gpu_device) for x in batch[:4]]
                trueval.append(tgt.cpu().numpy())
                pred.append(t.net.forward(vec, sca, msk).cpu().numpy())
        df = pd.DataFrame(np.c_[np.concatenate(trueval), np.concatenate(pred)],
                          columns=[f"true_{x}" for x in cfg["target"]] + [f"pred_{x}" for x in cfg["target"]])
        df[cfg["model_phys_name"]] = -999999
        df.to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--reinfer-raw", action="store_true")
    a = ap.parse_args()
    out = a.out_dir or os.path.join(a.run_dir, "picks")
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    model_dir = data.find_model_dir(a.run_dir)
    cfg = json.load(open(os.path.join(model_dir, "input.json")))
    meta = json.load(open(os.path.join(model_dir, "checkpoint_metadata.json")))
    n_ep = cfg["model"]["epochs"]
    ckpt = lambda e: os.path.join(model_dir, f"last_model_epoch_{e:04d}.zip")

    # 1. the run finished: every epoch logged and kept, metadata agrees, evaluation completed after the last epoch
    rows, evaluated = epochs.parse_valid_full(os.path.join(a.run_dir, "train.log"))
    try:
        p = epochs.picks(rows, n_ep)
    except ValueError as e:
        sys.exit(f"{a.run_dir}: {e}")
    missing = [e for e in range(n_ep) if not os.path.exists(ckpt(e))]
    problems = [f"missing checkpoints for epochs {missing}"] if missing else []
    if meta["last_model"]["epoch"] != n_ep - 1 or meta["best_model"]["epoch"] != p["raw"]:
        problems.append(f"checkpoint_metadata.json (last {meta['last_model']['epoch']}, best "
                        f"{meta['best_model']['epoch']}) disagrees with the log (last {n_ep - 1}, raw {p['raw']})")
    if cfg.get("sampler"):
        dc = np.load(os.path.join(model_dir, "draw_counts.npz"))["counts"]
        if dc.shape[0] != n_ep:
            problems.append(f"draw_counts.npz has {dc.shape[0]} epochs, expected {n_ep}")
    result = os.path.join(model_dir, "result.csv")
    if not evaluated or os.path.getmtime(result) < os.path.getmtime(ckpt(n_ep - 1)):
        problems.append("result.csv is not from this session's completed evaluation")
    if problems:
        sys.exit(f"{a.run_dir}: " + "; ".join(problems))

    # 2. the raw predictions give the reference test set; they must be finite
    _, _, pred, ref_fp = data.load_test_predictions(cfg, model_dir)
    if not all(np.isfinite(v).all() for v in pred.values()):
        sys.exit("non-finite predictions in result.csv")
    rules = {r: p[r] for r in OBJECTIVE if p[r] is not None}
    skipped = {r: "insufficient epochs" if r == "smoothed" else "skipped for smoke"
               for r in OBJECTIVE if p[r] is None}

    # 3. one inference per distinct epoch (raw reuses result.csv), then one picked folder and scorecard per rule
    os.makedirs(out)
    tmp = os.path.join(out, "inferred")
    os.makedirs(tmp)
    todo = {e for e in rules.values() if e != p["raw"]} | ({p["raw"]} if a.reinfer_raw else set())
    to_infer = {ckpt(e): os.path.join(tmp, f"result_epoch_{e:04d}.csv") for e in sorted(todo)}
    if to_infer:
        infer(cfg, model_dir, to_infer)
    if a.reinfer_raw:
        import polars as pl  # pylint: disable=C0415
        new, old = pl.read_csv(to_infer[ckpt(p["raw"])]), pl.read_csv(result)
        for t in cfg["target"]:
            n_, o_ = new[f"pred_{t}"].to_numpy(), old[f"pred_{t}"].to_numpy()
            diff = np.max(np.abs(n_ - o_) / np.maximum(np.abs(o_), 1e-12))
            print(f"re-inferred raw epoch {p['raw']}: max relative difference in pred_{t} = {diff:.2e}")
            if not diff < 1e-5:
                sys.exit("re-inference does not reproduce result.csv")
    summary = {"run_dir": os.path.abspath(a.run_dir), "model_dir": model_dir, "epochs": n_ep,
               "replay_stop_epoch": p["replay_stop_epoch"], "skipped": skipped, "picks": {},
               "test_fingerprint": ref_fp, "code": data.code_version(),
               "code_hashes": data.code_hashes(os.path.abspath(__file__)),
               "inputs": {n: data.sha256_file(os.path.join(model_dir, n)) for n in
                          ("result.csv", "input.json", "checkpoint_metadata.json")},
               "command": " ".join([sys.executable] + sys.argv)}
    for rule, e in rules.items():
        pdir, sdir = os.path.join(out, f"picked_{rule}"), os.path.join(out, f"scorecard_{rule}")
        os.makedirs(pdir)
        src = result if e == p["raw"] else to_infer[ckpt(e)]
        shutil.copyfile(src, os.path.join(pdir, "result.csv"))
        shutil.copyfile(os.path.join(model_dir, "input.json"), os.path.join(pdir, "input.json"))
        name = os.path.basename(ckpt(e))
        os.symlink(ckpt(e), os.path.join(pdir, name))
        row = rows[e]
        value = row[1] if OBJECTIVE[rule] == "checkpoint" else row[2]
        pick_meta = dict(meta, best_model={"epoch": e, "validation_loss": row[1], "filename": name},
                         pick={"rule": rule, "objective": OBJECTIVE[rule], "objective_value": value,
                               "replay_stop_epoch": p["replay_stop_epoch"] if rule == "replay_r08" else None})
        report.write_json(os.path.join(pdir, "checkpoint_metadata.json"), pick_meta)
        subprocess.run([sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), a.run_dir,
                        "--model-dir", pdir, "--out-dir", sdir], check=True)
        fp = json.load(open(os.path.join(sdir, "scorecard.json")))["test_set"]["fingerprint_sha256"]
        if fp != ref_fp:
            sys.exit(f"{rule}: test-set fingerprint {fp[:12]} differs from the run's {ref_fp[:12]}")
        summary["picks"][rule] = {"epoch": e, "checkpoint_loss": row[1], "weight_block_loss": row[2],
                                  "unweighted_loss": row[3], "scorecard": sdir}
    report.write_json(os.path.join(out, "picks.json"), summary, sidecar=True)
    print(json.dumps({r: v["epoch"] for r, v in summary["picks"].items()}), "skipped:", skipped)


if __name__ == "__main__":
    main()
