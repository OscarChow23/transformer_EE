#!/usr/bin/env python
"""Positive control for make_earlystop_view.py: r11_r08-50ep is r08 with early stopping off (configs otherwise identical
but for checkpoint retention and logging). Its early-stopped view must reproduce r08, which really early-stopped.

    python -I pcnumu/studies/20261126_flat-ext-earlystop/check_r08_control.py VIEW_DIR OUT_DIR

VIEW_DIR: where to build the view of r11_r08-50ep (refuses an existing one). OUT_DIR: report (control.json, control.md).
Checks: (1) effective configs differ only in the expected keys; (2) checkpoint_metadata.json equal; (3) every
"Epoch: N" line of r08's train.log up to the stop (batch losses, epoch losses) equals the view's; (4) every retained
checkpoint and best_model.zip: all tensors equal; (5) test predictions (r08 GPU eval vs the view's CPU re-inference);
(6) scorecard metrics, every leaf.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

RUNS = "/data/nova/chow/pcnumu-runs"
SRC = f"{RUNS}/r11/r11_r08-50ep/fhc"
REF = f"{RUNS}/r08_per-sample-flat/fhc"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
EXPECTED_CFG_DIFF = {"early_stopping.enabled", "save_path", "model_phys_name", "checkpointing", "log_valid_full"}


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        key = f"{p}.{k}" if p else k
        if isinstance(v, dict) and v:
            out.update(flat(v, key))
        else:
            out[key] = v
    return out


def mdir(run):
    (m,) = [os.path.join(run, d) for d in os.listdir(run) if d.startswith("model_")]
    return m


def epoch_lines(log, stop):
    with open(log, errors="replace") as f:
        return [ln for ln in f if ln.startswith("Epoch: ") and "valid_full" not in ln and "lr for next" not in ln
                and int(ln.split(",")[0].split()[1]) <= stop]


def main(view, out):
    os.makedirs(out, exist_ok=False)
    py = sys.executable
    subprocess.run([py, "-I", os.path.join(HERE, "make_earlystop_view.py"), SRC, view], check=True)
    subprocess.run([py, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), view], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL)
    R = {}
    a = flat(json.load(open(f"{REF}/effective_config.json")))
    b = flat(json.load(open(f"{SRC}/effective_config.json")))
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    diff = {k if not k.startswith("checkpointing") else "checkpointing" for k in diff}
    R["1_config_diff_only_expected"] = dict(passed=diff <= EXPECTED_CFG_DIFF, keys=sorted(diff))

    rm, vm = json.load(open(f"{mdir(REF)}/checkpoint_metadata.json")), json.load(open(f"{mdir(view)}/checkpoint_metadata.json"))
    keys = ["best_model", "last_model", "latest_checkpoint", "early_stopping"]
    mism = {k: dict(r08=rm[k], view=vm[k]) for k in keys if rm[k] != vm[k]}
    # retention differs by config (r08 keeps 5, r08-50ep 50): the view's window must end with r08's
    rr, vr = rm["retained_last_model_epoch_checkpoints"], vm["retained_last_model_epoch_checkpoints"]
    R["2_checkpoint_metadata_equal"] = dict(passed=not mism and vr[-len(rr):] == rr, mismatches=mism,
                                            retained_r08=rr, retained_view_n=len(vr))
    stop = rm["early_stopping"]["triggered_epoch"]

    la, lb = epoch_lines(f"{REF}/train.log", stop), epoch_lines(f"{view}/train.log", stop)
    first_bad = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    R["3_train_log_epoch_lines_equal"] = dict(passed=la == lb, n_lines_r08=len(la), n_lines_view=len(lb),
                                              first_mismatch=None if first_bad is None else [la[first_bad], lb[first_bad]])

    ck = {}
    for name in rm["retained_last_model_epoch_checkpoints"] + ["best_model.zip"]:
        x = torch.load(f"{mdir(REF)}/{name}", map_location="cpu", weights_only=True)
        y = torch.load(f"{mdir(view)}/{name}", map_location="cpu", weights_only=True)
        same = x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
        ck[name] = dict(tensors_equal=same, n_tensors=len(x))
    R["4_checkpoints_tensors_equal"] = dict(passed=all(c["tensors_equal"] for c in ck.values()), files=ck)

    pa, pb = pd.read_csv(f"{mdir(REF)}/result.csv"), pd.read_csv(f"{mdir(view)}/result.csv")
    cols = [c for c in pa.columns if c.startswith("pred_")]
    d = {c: float(np.max(np.abs(pa[c].to_numpy() - pb[c].to_numpy()))) for c in cols}
    t_equal = all(np.array_equal(pa[c], pb[c]) for c in pa.columns if c.startswith("true_"))
    R["5_test_predictions"] = dict(passed=t_equal and len(pa) == len(pb) and max(d.values()) < 1e-4, n=len(pa),
                                   truth_equal=t_equal, max_abs_pred_diff_gev=d,
                                   note="r08 = trainer's GPU eval; view = pick_epoch CPU re-inference; float32 rounding")

    sa = flat(json.load(open(f"{REF}/scorecard/scorecard.json"))["metrics"])
    sb = flat(json.load(open(f"{view}/scorecard/scorecard.json"))["metrics"])
    num = [k for k in sa if isinstance(sa[k], (int, float)) and not isinstance(sa[k], bool)]
    dev = {k: abs(sa[k] - sb.get(k, np.nan)) for k in num}
    worst = sorted(dev.items(), key=lambda kv: -np.nan_to_num(kv[1], nan=np.inf))[:5]
    R["6_scorecard_metrics"] = dict(passed=sa.keys() == sb.keys() and max(dev.values()) < 1e-6,
                                    n_leaves=len(sa), n_exactly_equal=sum(v == 0 for v in dev.values()),
                                    worst=[[k, sa[k], sb.get(k), v] for k, v in worst])
    ok = all(r["passed"] for r in R.values())
    rec = dict(passed=ok, source=SRC, reference=REF, view=view, stop_epoch=stop, checks=R,
               commit=subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               dirty=bool(subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout),
               command=" ".join([py] + sys.argv))
    json.dump(rec, open(os.path.join(out, "control.json"), "w"), indent=2, default=str)
    with open(os.path.join(out, "control.md"), "w") as f:
        f.write(f"# Control: early-stopped view of r11_r08-50ep vs r08 — {'PASS' if ok else 'FAIL'}\n\n")
        for k, r in R.items():
            f.write(f"- **{k}**: {'pass' if r['passed'] else 'FAIL'} — " +
                    json.dumps({x: y for x, y in r.items() if x not in ('passed', 'files')}, default=str) + "\n")
    print(open(os.path.join(out, "control.md")).read())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
