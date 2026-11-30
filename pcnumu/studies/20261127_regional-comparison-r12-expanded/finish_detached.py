"""Finish the family evaluation after disconnecting the interactive client."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from score_family_missing import MISSING, data, report, score_one


def read_ready(root, spec):
    label, trial, _, rule = spec
    path = root / "scorecards" / Path(trial).name / "scorecard.json"
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        return None
    digest = sidecar.read_text().split()[0]
    assert data.sha256_file(path) == digest, path
    card = json.loads(path.read_text())
    return dict(label=label, trial=trial, rule=rule, scorecard=str(path), scorecard_sha256=digest,
                model_dir=card["model_dir"], epoch=card["training"]["best_epoch"], seed=1,
                test_fingerprint=card["test_set"]["fingerprint_sha256"])


def old_session_running(sid):
    info = subprocess.run(["ps", "-s", str(sid), "-o", "stat="], text=True, capture_output=True)
    return any(row.strip() and not row.strip().startswith("Z") for row in info.stdout.splitlines())


def back_up(root, partial):
    if partial.exists():
        backup = root / "interrupted" / f"{partial.name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        backup.parent.mkdir(exist_ok=True)
        partial.rename(backup)
        print(f"Preserved partial output at {backup}", flush=True)


def finish(root, source, old_sid):
    print(f"Detached supervisor started on {os.uname().nodename}.", flush=True)
    active = {}
    render = [sys.executable, "-B", "-I", "-u", str(HERE.with_name("render_by_family.py")),
              "--source", str(source), "--out", str(root)]
    recovered = False
    while True:
        for family, process in list(active.items()):
            if process.poll() is not None:
                if process.returncode != 0:
                    raise RuntimeError(f"{family.upper()} renderer exited with status {process.returncode}")
                del active[family]
        cards = {spec[0]: read_ready(root, spec) for spec in MISSING}
        for family in ("r12", "r10"):
            if family in active or (root / family / "provenance.json").is_file():
                continue
            if all(cards[spec[0]] for spec in MISSING if spec[1].startswith(family + "/")):
                back_up(root, root / family)
                active[family] = subprocess.Popen(render + ["--family", family])
        if not old_session_running(old_sid):
            pending = [spec for spec in MISSING if cards[spec[0]] is None]
            if pending:
                if recovered:
                    raise RuntimeError("Some scorecards are still missing after recovery")
                recovered = True
                print("The original process ended. Restarting only unfinished scores.", flush=True)
                for spec in pending:
                    back_up(root, root / "scorecards" / Path(spec[1]).name)
                with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
                    for _ in pool.map(score_one, [root] * len(pending), pending):
                        pass
                continue
            scoring = root / "scoring.json"
            if not scoring.is_file():
                report.write_json(scoring, dict(
                    script=str(HERE), code=data.code_version(),
                    code_sha256=data.code_hashes(str(HERE), str(HERE.with_name("score_family_missing.py"))),
                    command=" ".join(sys.argv), recovered=True, cards=list(cards.values()),
                ))
            if not active and all((root / f / "provenance.json").is_file() for f in ("r10", "r11", "r12")):
                subprocess.run(render + ["--finalize"], check=True)
                print(f"All figure sets are ready. Index: {root / 'README.md'}", flush=True)
                return
        time.sleep(5)


if __name__ == "__main__":
    finish(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
