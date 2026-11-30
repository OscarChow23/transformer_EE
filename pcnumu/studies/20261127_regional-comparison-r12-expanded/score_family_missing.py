"""Score the completed seed-one configurations missing saved comparison scorecards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shlex
import sys

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
from pcnumu.core import data, epochs, report
from pcnumu.eval import pick_epoch, scorecard

RUNS = Path("/data/nova/chow/pcnumu-runs")
# Label, trial path, model directory from the run inventory, checkpoint rule.
MISSING = (
    ("B2n P25 a0.5", "r12/r12_b2n-lin-P25-a0.5", "model_d4faf7d60a314f76527d5c27b775688a", "smoothed"),
    ("B2n P12.5 a0.9", "r12/r12_b2n-lin-P12.5-a0.9", "model_4ee748d6b3a7706ea6c78b07eaaf101d", "smoothed"),
    ("cosBlue-50ep", "r10/r10_cos-blue-50ep", "model_7d795e8c3de284a2d067092c9773eac2", "smoothed"),
    ("cosRed-50ep", "r10/r10_cos-red-50ep", "model_bfa5f32f24087c59dac95050a02b2e83", "smoothed"),
    ("cosBlue", "r10/r10_cos-blue", "model_c2524909abcaa735020a2c21273a673a", "early-stopped best"),
    ("cosRed", "r10/r10_cos-red", "model_1a6fe1ac94770c79265bdcae146d18c2", "early-stopped best"),
)


def score_one(out, spec):
    label, trial, folder, rule = spec
    run = RUNS / trial / "fhc"
    source = run / folder
    config = json.loads((source / "input.json").read_text())
    meta = json.loads((source / "checkpoint_metadata.json").read_text())
    assert config["seed"] == 1
    losses, sessions = data.parse_losses(run / "train.log")
    assert sessions == 1
    dest = out / "scorecards" / Path(trial).name
    dest.mkdir(parents=True)
    model = source
    if rule == "smoothed":
        rows, ep, evaluated = epochs.parse_log(run / "train.log")
        n = config["model"]["epochs"]
        picks = epochs.picks(rows, ep, n)
        assert evaluated and meta["last_model"]["epoch"] == n - 1
        assert picks["raw"] == meta["best_model"]["epoch"]
        epoch = picks["smoothed"]
        name = f"last_model_epoch_{epoch:04d}.zip"
        checkpoint = source / name
        assert checkpoint.is_file()
        model = dest / "picked_smoothed"
        model.mkdir()
        (model / name).symlink_to(checkpoint)
        (model / "input.json").symlink_to(source / "input.json")
        if epoch == picks["raw"]:
            (model / "result.csv").symlink_to(source / "result.csv")
        else:
            print(f"{label}: evaluating saved epoch {epoch} on CPU", flush=True)
            pick_epoch.infer(dict(config, num_workers=2), {str(checkpoint): str(model / "result.csv")})
        picked = dict(meta, best_model=dict(epoch=epoch, validation_loss=rows[epoch][1], filename=name),
                      pick=dict(rule="smoothed", objective=pick_epoch.OBJECTIVE["smoothed"],
                                objective_value=picks["smoothed_value"]))
        report.write_json(model / "checkpoint_metadata.json", picked)
    else:
        assert meta["early_stopping"]["triggered"] and (source / "best_model.zip").is_file()
        epoch = meta["best_model"]["epoch"]
    sample, truth, pred, fingerprint = data.load_test_predictions(config, str(model))
    assert all(np.isfinite(values).all() for values in pred.values())
    card = scorecard.build_scorecard(config, str(model), str(run), sample, truth, pred, fingerprint, losses, sessions)
    path = dest / "scorecard.json"
    digest = report.write_json(path, card, sidecar=True)
    print(f"{label}: scored {sample.size:,} events, checkpoint {epoch}, {fingerprint[:12]}", flush=True)
    return dict(label=label, trial=trial, model_dir=str(model), scorecard=str(path),
                scorecard_sha256=digest, epoch=epoch, rule=rule, seed=config["seed"],
                test_fingerprint=fingerprint, original_model_dir=str(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        cards = list(pool.map(score_one, [root] * len(MISSING), MISSING))
    assert len({card["test_fingerprint"] for card in cards}) == 1
    report.write_json(root / "scoring.json", dict(
        script=str(HERE), code=data.code_version(),
        code_sha256=data.code_hashes(str(HERE), pick_epoch.__file__, scorecard.__file__),
        command=shlex.join([sys.executable, "-B", "-I", "-u"] + sys.argv),
        cards=cards,
    ))


if __name__ == "__main__":
    main()
