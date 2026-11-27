#!/usr/bin/env python
"""Extra checkpoint picks for the finished r11/r12 fixed-length FHC runs (Oscar, 27 Nov), scored on the test set.

Rules (all chosen without looking at the test set):
  unweighted_raw       first lowest unweighted validation loss (valid_full `unweighted`)
  unweighted_smoothed  lowest 5-epoch centred moving average of the unweighted validation loss
  last                 the final epoch
  avg_last5            parameters averaged over the last 5 epoch checkpoints (no BatchNorm in the model, so no
                       statistics to recompute); a post-hoc ensemble-like model, not a training checkpoint

    python -I pcnumu/studies/20261127_extra-picks/extra_picks.py OUT_DIR

Inference as pick_epoch.infer (same loader and model factories; GPU if visible). Each pick gets
OUT_DIR/<run>/picked_<rule>/ and OUT_DIR/<run>/scorecard_<rule>/ via pcnumu/eval/scorecard.py; the test-set
fingerprint must equal the run's own. OUT_DIR/summary.md tables these next to the existing picks (RUN_DIR/picks).
"""
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, os.path.join(REPO, "pcnumu/eval")]
from pcnumu.core import data, epochs, report  # noqa: E402
import pick_epoch  # noqa: E402

R = "/data/nova/chow/pcnumu-runs"
RUNS = ["r11/r11_r08-50ep", "r12/r12_flat-ext", "r12/r12_flat-ext-s1none", "r11/r11_sampler-B2n",
        "r12/r12_b2n-lin-P12.5-a0.5", "r12/r12_b2n-lin-P12.5-a0.9", "r12/r12_b2n-lin-P6.25-a0.5",
        "r12/r12_b2n-lin-P25-a0.5"]
OLD = ["replay_r08", "smoothed", "raw"]
NEW = ["unweighted_raw", "unweighted_smoothed", "last", "avg_last5"]


def average(ckpts, out):
    import torch  # pylint: disable=C0415
    sds = [torch.load(c, map_location="cpu", weights_only=True) for c in ckpts]
    avg = {k: (sum(sd[k].double() for sd in sds) / len(sds)).to(sds[0][k].dtype)
           if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
    torch.save(avg, out)


def metrics(sc):
    d = json.load(open(sc))
    m, e = d["metrics"], d["ellipse"]["by_sample"]
    return ([100 * m["trueE"][s]["resolution"] for s in ("1", "2", "3", "all")]
            + [100 * m["trueE"]["all"]["bias"], 100 * m["trueLepE"]["all"]["resolution"]]
            + [100 * e[s]["fraction"] for s in ("1", "2", "3", "all")], d["test_set"]["fingerprint_sha256"])


def main(out):
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    os.makedirs(out)
    table, prov = [], {}
    for run in RUNS:
        rd = f"{R}/{run}/fhc"
        (md,) = glob.glob(os.path.join(rd, "model_*"))
        cfg = json.load(open(os.path.join(md, "input.json")))
        n = cfg["model"]["epochs"]
        rows, _, done = epochs.parse_log(os.path.join(rd, "train.log"))
        assert done and len(rows) == n, run
        unw = [r[3] for r in rows]
        ep = {"unweighted_raw": epochs.first_min(unw), "unweighted_smoothed": epochs.smoothed(unw)[0], "last": n - 1}
        ck = lambda e: os.path.join(md, f"last_model_epoch_{e:04d}.zip")  # noqa: E731
        od = os.path.join(out, os.path.basename(run))
        os.makedirs(os.path.join(od, "inferred"))
        avg = os.path.join(od, "inferred", "avg_last5.pt")
        average([ck(e) for e in range(n - 5, n)], avg)
        jobs = {ck(e): os.path.join(od, "inferred", f"result_epoch_{e:04d}.csv") for e in sorted(set(ep.values()))}
        jobs[avg] = os.path.join(od, "inferred", "result_avg_last5.csv")
        pick_epoch.infer(cfg, jobs)
        ref = json.load(open(os.path.join(rd, "picks", "picks.json")))
        meta = json.load(open(os.path.join(md, "checkpoint_metadata.json")))
        for rule in NEW:
            pdir, sdir = os.path.join(od, f"picked_{rule}"), os.path.join(od, f"scorecard_{rule}")
            os.makedirs(pdir)
            src = jobs[avg] if rule == "avg_last5" else jobs[ck(ep[rule])]
            os.symlink(src, os.path.join(pdir, "result.csv"))
            os.symlink(os.path.join(md, "input.json"), os.path.join(pdir, "input.json"))
            e = n - 1 if rule == "avg_last5" else ep[rule]
            report.write_json(os.path.join(pdir, "checkpoint_metadata.json"), dict(
                meta, best_model={"epoch": e, "validation_loss": rows[e][1], "filename": None},
                pick={"rule": rule, "epoch": e, "averaged_epochs": list(range(n - 5, n)) if rule == "avg_last5" else None,
                      "unweighted_loss": unw[e]}))
            subprocess.run([sys.executable, "-I", os.path.join(REPO, "pcnumu/eval/scorecard.py"), rd,
                            "--model-dir", pdir, "--out-dir", sdir], check=True, capture_output=True)
        for rule in OLD + NEW:
            sc = (os.path.join(rd, "picks", f"scorecard_{rule}", "scorecard.json") if rule in OLD
                  else os.path.join(od, f"scorecard_{rule}", "scorecard.json"))
            v, fp = metrics(sc)
            assert fp == ref["test_fingerprint"], (run, rule)
            e = (ref["picks"][rule]["epoch"] if rule in OLD else f"{n - 5}-{n - 1}" if rule == "avg_last5"
                 else ep[rule])
            table.append((os.path.basename(run), rule, e, v))
        prov[run] = dict(epochs=ep, n_epochs=n, picks_json_sha256=data.sha256_file(os.path.join(rd, "picks", "picks.json")))
        print(run, ep, flush=True)
    head = ("| run | pick | epoch | trueE res S1 | S2 | S3 | all | trueE bias all | trueLepE res all | ellipse S1 | S2 | "
            "S3 | all |\n|" + "---|" * 13)
    lines = [f"| {r} | {k} | {e} | " + " | ".join(f"{x:.2f}" if i < 6 else f"{x:.1f}" for i, x in enumerate(v)) + " |"
             for r, k, e, v in table]
    open(os.path.join(out, "summary.md"), "w").write(
        "# Extra checkpoint picks, FHC test set (%), one seed each\n\nExisting picks (replay_r08, smoothed, raw) from "
        "RUN_DIR/picks; new ones from this script. Sampler runs: matched validation, fixed epochs, replayed r08 stop; "
        "the unweighted rules use every validation event at weight 1.\n\n" + head + "\n" + "\n".join(lines) + "\n")
    report.write_json(os.path.join(out, "provenance.json"), dict(
        runs=prov, code=data.code_version(), code_hashes=data.code_hashes(os.path.abspath(__file__)),
        command=" ".join([sys.executable] + sys.argv)))
    print("\n".join([head] + lines))


if __name__ == "__main__":
    main(sys.argv[1])
