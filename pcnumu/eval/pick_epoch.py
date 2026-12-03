#!/usr/bin/env python
"""Pick the checkpoint of a finished fixed-length run by the agreed rules, and score each pick on the test set.

    CUDA_VISIBLE_DEVICES= python -I pcnumu/eval/pick_epoch.py RUN_DIR [--out-dir DIR] [--reinfer-raw]

RUN_DIR is one horn's run folder (train.log and exactly one model_*/). For configs that log `valid_full` (sampler,
log_valid_full), plan r08-comparisons-20261119 section 3 and code plan sampler-implementation.md change 6:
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
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from pcnumu.core import data, epochs, report  # noqa: E402

OBJECTIVE = {
    "smoothed": "checkpoint_5epoch_mean",
    "raw": "checkpoint",
    "replay_r08": "weight_block",
    "unweighted_smoothed": "unweighted_5epoch_mean",
    "unweighted_smoothed_w7": "unweighted_7epoch_mean",
    "unweighted_smoothed_w13": "unweighted_13epoch_mean",
    "unweighted_trough": "unweighted_5epoch_mean_trough7",
}
DEFAULT_RULES = ("smoothed", "raw", "replay_r08")
SKIP_REASON = {
    "smoothed": "insufficient epochs",
    "unweighted_smoothed": "insufficient epochs",
    "unweighted_smoothed_w7": "insufficient epochs",
    "unweighted_smoothed_w13": "insufficient epochs",
    "unweighted_trough": "no trough after 7-epoch rise (still falling or too short)",
    "replay_r08": "skipped for smoke",
}


def window_info_for(rule, e, n_ep):
    if rule == "unweighted_smoothed_w7":
        return {"window": 7, "last_eligible_centre": e == n_ep - 4}
    if rule == "unweighted_smoothed_w13":
        return {"window": 13, "last_eligible_centre": e == n_ep - 7}
    return {}


def infer(cfg, jobs):
    """jobs = {checkpoint path: result.csv path}. Test-set predictions as MVtrainer.eval() writes them, built from the
    loader and model factories so nothing is written near the model folder."""
    import pandas as pd  # pylint: disable=C0415
    import torch  # pylint: disable=C0415
    from transformer_ee.dataloader.load import get_train_valid_test_dataloader  # pylint: disable=C0415
    from transformer_ee.model import create_model  # pylint: disable=C0415
    from transformer_ee.utils import get_gpu  # pylint: disable=C0415

    _, _, testloader, _ = get_train_valid_test_dataloader(cfg)
    device = get_gpu()
    net = create_model(cfg).to(device)
    for ckpt, out_csv in jobs.items():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.eval()
        trueval, pred = [], []
        with torch.inference_mode():
            for batch in testloader:
                vec, sca, msk, tgt = [x.to(device) for x in batch[:4]]
                trueval.append(tgt.cpu().numpy())
                pred.append(net.forward(vec, sca, msk).cpu().numpy())
        pred = np.concatenate(pred)
        if not np.isfinite(pred).all():
            bad = [t for j, t in enumerate(cfg["target"]) if not np.isfinite(pred[:, j]).all()]
            sys.exit(f"{os.path.basename(ckpt)}: non-finite test predictions for {bad}")
        df = pd.DataFrame(np.c_[np.concatenate(trueval), pred],
                          columns=[f"true_{x}" for x in cfg["target"]] + [f"pred_{x}" for x in cfg["target"]])
        df[cfg["model_phys_name"]] = -999999
        df.to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--reinfer-raw", action="store_true")
    ap.add_argument("--rules", nargs="+", choices=list(OBJECTIVE) + ["all"], default=list(DEFAULT_RULES),
                    help="selection rules to score (default: smoothed raw replay_r08; use 'all' to include natural rules)")
    a = ap.parse_args()
    selected_rules = list(OBJECTIVE) if "all" in a.rules else list(dict.fromkeys(a.rules))
    run_dir = os.path.abspath(a.run_dir)
    out = os.path.abspath(a.out_dir or os.path.join(run_dir, "picks"))
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    models = glob.glob(os.path.join(run_dir, "model_*"))
    if len(models) != 1:
        sys.exit(f"{run_dir}: expected exactly one model_* folder, found {len(models)}")
    model_dir = models[0]
    cfg = json.load(open(os.path.join(model_dir, "input.json")))
    meta = json.load(open(os.path.join(model_dir, "checkpoint_metadata.json")))
    n_ep = cfg["model"]["epochs"]
    ckpt = lambda e: os.path.join(model_dir, f"last_model_epoch_{e:04d}.zip")

    # 1. the run finished: every epoch logged and kept, metadata agrees, evaluation completed after the last epoch
    rows, ep_lines, evaluated = epochs.parse_log(os.path.join(run_dir, "train.log"))
    try:
        p = epochs.picks(rows, ep_lines, n_ep)
    except ValueError as e:
        sys.exit(f"{run_dir}: {e}")
    missing = [e for e in range(n_ep) if not os.path.exists(ckpt(e))]
    result = os.path.join(model_dir, "result.csv")
    if missing or not os.path.exists(result):
        sys.exit(f"{run_dir}: missing checkpoints for epochs {missing} or result.csv")
    problems = []
    if meta["last_model"]["epoch"] != n_ep - 1 or meta["best_model"]["epoch"] != p["raw"]:
        problems.append(f"checkpoint_metadata.json (last {meta['last_model']['epoch']}, best "
                        f"{meta['best_model']['epoch']}) disagrees with the log (last {n_ep - 1}, raw {p['raw']})")
    if cfg.get("sampler"):
        dc = np.load(os.path.join(model_dir, "draw_counts.npz"))["counts"]
        if dc.shape[0] != n_ep:
            problems.append(f"draw_counts.npz has {dc.shape[0]} epochs, expected {n_ep}")
    if not evaluated or os.stat(result).st_mtime_ns <= os.stat(ckpt(n_ep - 1)).st_mtime_ns:
        problems.append("result.csv is not from this session's completed evaluation")
    if problems:
        sys.exit(f"{run_dir}: " + "; ".join(problems))

    # 2. the raw predictions give the reference test set; they must be finite
    _, _, pred, ref_fp = data.load_test_predictions(cfg, model_dir)
    if not all(np.isfinite(v).all() for v in pred.values()):
        sys.exit("non-finite predictions in result.csv")
    rules = {r: p[r] for r in selected_rules if p[r] is not None}
    skipped = {r: SKIP_REASON.get(r, "not available") for r in selected_rules if p[r] is None}

    # 3. one inference per distinct epoch (raw reuses result.csv), then one picked folder and scorecard per rule
    os.makedirs(out)
    tmp = os.path.join(out, "inferred")
    os.makedirs(tmp)
    todo = {e for e in rules.values() if e != p["raw"]} | ({p["raw"]} if a.reinfer_raw else set())
    to_infer = {ckpt(e): os.path.join(tmp, f"result_epoch_{e:04d}.csv") for e in sorted(todo)}
    if to_infer:
        infer(cfg, to_infer)
    if a.reinfer_raw:
        import polars as pl  # pylint: disable=C0415
        new, old = pl.read_csv(to_infer[ckpt(p["raw"])]), pl.read_csv(result)
        for t in cfg["target"]:
            n_, o_ = new[f"pred_{t}"].to_numpy(), old[f"pred_{t}"].to_numpy()
            diff = np.max(np.abs(n_ - o_) / np.maximum(np.abs(o_), 1e-12))
            print(f"re-inferred raw epoch {p['raw']}: max relative difference in pred_{t} = {diff:.2e}")
            if not diff < 1e-5:
                sys.exit("re-inference does not reproduce result.csv")
    summary = {"run_dir": run_dir, "model_dir": model_dir, "epochs": n_ep,
               "replay_stop_epoch": p["replay_stop_epoch"],
               "unweighted_trough_trigger": p["unweighted_trough_trigger"],
               "skipped": skipped, "picks": {},
               "test_fingerprint": ref_fp, "code": data.code_version(),
               "code_hashes": data.code_hashes(os.path.abspath(__file__)),
               "inputs": {n: data.sha256_file(os.path.join(model_dir, n)) for n in
                          ("result.csv", "input.json", "checkpoint_metadata.json")},
               "command": " ".join([sys.executable] + sys.argv)}
    value = {
        "smoothed": p["smoothed_value"],
        "unweighted_smoothed": p["unweighted_smoothed_value"],
        "unweighted_smoothed_w7": p["unweighted_smoothed_w7_value"],
        "unweighted_smoothed_w13": p["unweighted_smoothed_w13_value"],
        "unweighted_trough": p["unweighted_trough_value"],
    }
    for rule, e in rules.items():
        pdir, sdir = os.path.join(out, f"picked_{rule}"), os.path.join(out, f"scorecard_{rule}")
        os.makedirs(pdir)
        shutil.copyfile(result if e == p["raw"] else to_infer[ckpt(e)], os.path.join(pdir, "result.csv"))
        shutil.copyfile(os.path.join(model_dir, "input.json"), os.path.join(pdir, "input.json"))
        name = os.path.basename(ckpt(e))
        os.symlink(ckpt(e), os.path.join(pdir, name))
        if not os.path.isfile(os.path.join(pdir, name)):
            sys.exit(f"{rule}: checkpoint link {os.path.join(pdir, name)} does not resolve")
        row = rows[e]
        obj = value.get(rule, row[2] if rule == "replay_r08" else row[1])
        pick_meta = dict(meta, best_model={"epoch": e, "validation_loss": row[1], "filename": name},
                         pick={"rule": rule, "objective": OBJECTIVE[rule], "objective_value": obj,
                               "replay_stop_epoch": p["replay_stop_epoch"] if rule == "replay_r08" else None,
                               "trough_trigger_epoch": p["unweighted_trough_trigger"] if rule == "unweighted_trough" else None})
        window_info = window_info_for(rule, e, n_ep)
        if window_info:
            pick_meta["pick"].update(window_info)
        report.write_json(os.path.join(pdir, "checkpoint_metadata.json"), pick_meta)
        subprocess.run([sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), run_dir,
                        "--model-dir", pdir, "--out-dir", sdir], check=True)
        fp = json.load(open(os.path.join(sdir, "scorecard.json")))["test_set"]["fingerprint_sha256"]
        if fp != ref_fp:
            sys.exit(f"{rule}: test-set fingerprint {fp[:12]} differs from the run's {ref_fp[:12]}")
        summary["picks"][rule] = {"epoch": e, "objective": OBJECTIVE[rule], "objective_value": obj,
                                  "checkpoint_loss": row[1], "weight_block_loss": row[2], "unweighted_loss": row[3],
                                  "scorecard": sdir, **window_info}
    report.write_json(os.path.join(out, "picks.json"), summary, sidecar=True)
    print(json.dumps({r: v["epoch"] for r, v in summary["picks"].items()}), "skipped:", skipped)


if __name__ == "__main__":
    main()
