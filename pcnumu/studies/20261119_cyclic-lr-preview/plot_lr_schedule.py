"""Plot the FHC learning-rate schedules configured for r08 and the three r10 runs."""
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
sys.path.insert(0, str(REPO))
from pcnumu.core import style  # noqa: E402
from transformer_ee.train.scheduler import lr_factor  # noqa: E402

RUNS = REPO.parent / "pcnumu-runs"
OUT = REPO.parent / "pcnumu-analysis/plans/r08-comparisons-20261119/lr-schedules"
SERIES = [
    ("r08_per-sample-flat", "r08 · Constant"),
    ("r10/r10_cos-blue", "Blue · Log cosine (10 epochs, ×5)"),
    ("r10/r10_cos-red", "Red · Log cosine (10 epochs, ×10)"),
    ("r10/r10_cos-flipgreen", "Green · Linear cosine (25 epochs)"),
]


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    style.use()
    fig, ax = style.figure(size=(8.0, 4.9))
    lines = []
    inputs = []
    for (run, label), series_style in zip(SERIES, style.SERIES):
        config_path = RUNS / run / "fhc/effective_config.json"
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        inputs.append(f"{hashlib.sha256(config_bytes).hexdigest()}  {config_path}")
        epochs = config["model"]["epochs"]
        elapsed = np.linspace(0, epochs, epochs * 200 + 1)
        base_lr = config["optimizer"]["kwargs"]["lr"]
        schedule = config.get("lr_scheduler")
        rates = np.full_like(elapsed, base_lr)
        if schedule:
            rates *= [lr_factor(schedule, t) for t in elapsed]
        line, = ax.plot(elapsed, rates, color=series_style["color"],
                        ls=series_style["ls"], lw=1.8, label=label)
        lines.append(line)

    ax.set_yscale("log")
    ax.set_xlim(0, 50)
    ax.set_ylim(6e-6, 2e-3)
    ax.set_xticks(range(0, 51, 5))
    style.labels(ax, "Epoch", "Learning rate")
    ax.legend(handles=[lines[i] for i in (0, 3, 1, 2)], loc="lower center",
              bbox_to_anchor=(0.5, 1.025), ncols=2, handlelength=2.5)
    caption = (
        "Configured FHC learning rate versus elapsed epoch on a logarithmic y-axis. "
        "r08 stays at 1e-4. Blue and Red cycle every 10 epochs on a log scale around 1e-4, "
        "multiplying or dividing that rate by up to 5 and 10, respectively. "
        "The flipped Green schedule cycles every 25 epochs on a linear scale, "
        "starting at 1e-5 and peaking at 1.9e-4 at epochs 12.5 and 37.5. "
        "The curves are calculated from the saved training configs over the full 50-epoch budget. "
        "During training the schedules update every optimizer step."
    )
    commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"], text=True))
    command = shlex.join([sys.executable, *sys.orig_argv[1:]])
    OUT.mkdir()
    style.save(fig, OUT, "lr_schedules", caption=caption)
    (OUT / "provenance.txt").write_text(
        f"script: {SCRIPT}\ncommit: {commit} dirty={dirty}\ncommand: {command}\n"
        "test-set fingerprint: N/A (schedule curves from configuration)\n"
        "inputs (SHA-256):\n" + "\n".join(inputs) + "\n"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
