#!/usr/bin/env python
"""Build the early-stopped view of a fixed-length (early stopping off) run: what the run would have been with r08's
early stopping on, from the replayed stop in pick_epoch.py (picks.json, rule replay_r08).

    python -I pcnumu/studies/20261126_flat-ext-earlystop/make_earlystop_view.py SRC_RUN_DIR DST_RUN_DIR

Valid only when training does not depend on the total epoch count (no LR schedule over model.epochs) and is seeded:
then an early-stopped job is identical to the fixed-length one up to the stop epoch (shown for r08 vs r11_r08-50ep).
Writes DST_RUN_DIR (refuses an existing one) with:
  model_<same hash>/  last_model_epoch_0000..STOP.zip, best_model.zip (= picked epoch), last_model.zip (= STOP),
                      input.json (early_stopping.enabled true), checkpoint_metadata.json (rewritten), result.csv
                      (picked_replay_r08's test inference), trainset_stat.json; checkpoints are copies, not links
  train.log           the source log up to the end of the stop epoch (a pure prefix; nothing added)
  effective_config.json (early_stopping.enabled true), flattening/ (copy)
  derived.json        source, rule, stop and picked epochs, sha256 of every source and written file, code commit
The scorecard is made afterwards with pcnumu/eval/scorecard.py DST_RUN_DIR.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(src, dst):
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    picks = json.load(open(os.path.join(src, "picks", "picks.json")))
    stop, best = picks["replay_stop_epoch"], picks["picks"]["replay_r08"]["epoch"]
    if stop is None:
        sys.exit("the replayed early stop never fires: the early-stopped run is the full run")
    (mdir,) = glob.glob(os.path.join(src, "model_*"))
    cfg = json.load(open(os.path.join(src, "effective_config.json")))
    if cfg.get("lr_scheduler"):
        sys.exit("run has an LR scheduler: an early-stopped job need not match the fixed-length one")
    es = cfg["early_stopping"]
    picked = os.path.join(src, "picks", "picked_replay_r08")

    out_m = os.path.join(dst, os.path.basename(mdir))
    os.makedirs(out_m)
    files = {}  # written path (relative to dst) -> source path

    def copy(s, rel):
        shutil.copyfile(s, os.path.join(dst, rel))
        files[rel] = s

    m = os.path.basename(mdir)
    keep_n = json.load(open(os.path.join(mdir, "checkpoint_metadata.json")))["keep_last_n_epoch_checkpoints"]
    for e in range(max(0, stop + 1 - keep_n), stop + 1):  # the trainer's rolling window at the stop
        copy(os.path.join(mdir, f"last_model_epoch_{e:04d}.zip"), f"{m}/last_model_epoch_{e:04d}.zip")
    copy(os.path.join(mdir, f"last_model_epoch_{best:04d}.zip"), f"{m}/best_model.zip")
    if stop != best:
        copy(os.path.join(mdir, f"last_model_epoch_{stop:04d}.zip"), f"{m}/last_model.zip")
    copy(os.path.join(picked, "result.csv"), f"{m}/result.csv")
    copy(os.path.join(mdir, "trainset_stat.json"), f"{m}/trainset_stat.json")
    shutil.copytree(os.path.join(src, "flattening"), os.path.join(dst, "flattening"))

    for name, d in (("effective_config.json", dst), ("input.json", out_m)):
        s = os.path.join(src, name) if name == "effective_config.json" else os.path.join(mdir, name)
        c = json.load(open(s))
        c["early_stopping"] = dict(c["early_stopping"], enabled=True)
        json.dump(c, open(os.path.join(d, name), "w"), indent=4)

    # validation losses per epoch as the trainer logged them (valid_full checkpoint loss)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    from pcnumu.core import epochs  # pylint: disable=C0415
    rows, _, _ = epochs.parse_log(os.path.join(src, "train.log"))
    vl = {r[0]: r[1] for r in rows}
    # checkpoint_metadata.json as MVtrainer._write_checkpoint_metadata writes it after an early stop
    # (last_model.zip exists only when it differs from best, as _finalize_checkpoint_layout leaves it)
    keep = json.load(open(os.path.join(mdir, "checkpoint_metadata.json")))["keep_last_n_epoch_checkpoints"]
    last_fn = "last_model.zip" if stop != best else None
    latest = (stop, last_fn) if last_fn else (best, "best_model.zip")
    meta = dict(best_model=dict(epoch=best, validation_loss=vl[best], filename="best_model.zip"),
                last_model=dict(epoch=stop, validation_loss=vl[stop], filename=last_fn),
                latest_checkpoint=dict(epoch=latest[0], validation_loss=vl[latest[0]], filename=latest[1]),
                keep_last_n_epoch_checkpoints=keep,
                retained_last_model_epoch_checkpoints=[f"last_model_epoch_{e:04d}.zip"
                                                       for e in range(max(0, stop + 1 - keep), stop + 1)],
                early_stopping=dict(enabled=True, window=es["window"], min_delta_pct=es["min_delta_pct"],
                                    triggered=True, triggered_epoch=stop))
    json.dump(meta, open(os.path.join(out_m, "checkpoint_metadata.json"), "w"), indent=4)

    # train.log: pure prefix up to (not including) the first line of epoch stop+1
    with open(os.path.join(src, "train.log"), errors="replace") as f, open(os.path.join(dst, "train.log"), "w") as g:
        for line in f:
            if line.startswith(f"Epoch: {stop + 1},"):
                break
            g.write(line)

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    git = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()  # noqa
    bad = [r for r, s in files.items() if sha(os.path.join(dst, r)) != sha(s)]
    if bad:
        sys.exit(f"copy mismatch: {bad}")
    rec = dict(kind="early-stopped view of a fixed-length run (derived, not a training job)", source_run_dir=src,
               rule="replay_r08: MVtrainer early stop replayed on the logged weight_block loss (pcnumu/core/epochs.py)",
               early_stopping=dict(es, enabled=True), stop_epoch=stop, picked_epoch=best,
               picks_json_sha256=sha(os.path.join(src, "picks", "picks.json")),
               copied={r: dict(source=s, sha256=sha(s)) for r, s in sorted(files.items())},
               written_sha256={r: sha(os.path.join(dst, r)) for r in
                               ("train.log", "effective_config.json", f"{m}/input.json", f"{m}/checkpoint_metadata.json")},
               code=dict(script=os.path.abspath(__file__), commit=git("rev-parse", "HEAD"),
                         dirty=bool(git("status", "--porcelain")), script_sha256=sha(os.path.abspath(__file__))),
               command=" ".join([sys.executable] + sys.argv))
    json.dump(rec, open(os.path.join(dst, "derived.json"), "w"), indent=2)
    print(f"wrote {dst}: stop {stop}, best {best}, {stop + 1} epoch checkpoints")


if __name__ == "__main__":
    main(*sys.argv[1:3])
