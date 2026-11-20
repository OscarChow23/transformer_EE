"""Picking a checkpoint epoch after a fixed-length run (code plan sampler-implementation.md, change 6).

Inputs are the full-precision `valid_full` lines that train_LCL prints for sampler and log_valid_full configs:
    Epoch: N, valid_full: checkpoint=<float> weight_block=<float> unweighted=<float>
"""
import math
import re

VALID_FULL = re.compile(r"^Epoch: (\d+), valid_full: checkpoint=(\S+) weight_block=(\S+) unweighted=(\S+)\s*$")
EPOCH_LINE = re.compile(r"^Epoch: (\d+), train_loss: (\S+), valid_loss: (\S+)\s*$")  # as core/data.parse_losses
WINDOW, MIN_DELTA_PCT = 5, 0.1  # the smoothing window, and r08's early-stopping rule


def parse_log(log_path):
    """From the LAST session of train.log (it starts at "Start Time:"): (valid_full rows, epoch-line epochs, evaluated).
    rows = [(epoch, checkpoint, weight_block, unweighted)]; evaluated = an "End Time:" line follows the session's last
    epoch line (train_wide finished training and evaluation)."""
    rows, ep, evaluated, started = [], [], False, False
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("Start Time:"):
                rows, ep, evaluated, started = [], [], False, True
            elif line.startswith("End Time:"):
                evaluated = started
            elif (m := VALID_FULL.match(line)):
                rows.append((int(m.group(1)),) + tuple(float(x) for x in m.groups()[1:]))
                evaluated = False
            elif (m := EPOCH_LINE.match(line)):
                ep.append(int(m.group(1)))
                evaluated = False
    return rows, ep, evaluated


def first_min(loss, upto=None):
    """First epoch with the lowest loss (the trainer saves best_model.zip on a strict improvement)."""
    x = loss[:None if upto is None else upto + 1]
    return x.index(min(x))


def smoothed(loss, window=WINDOW):
    """(epoch, its centred moving average) with the lowest average over full windows only; (None, None) if too short."""
    h = window // 2
    if len(loss) < window:
        return None, None
    avg = {e: sum(loss[e - h:e + h + 1]) / window for e in range(h, len(loss) - h)}
    e = min(avg, key=lambda k: (avg[k], k))
    return e, avg[e]


def replay_early_stop(loss, window=WINDOW, min_delta_pct=MIN_DELTA_PCT):
    """(stop epoch or None, picked epoch): MVtrainer._should_early_stop applied after each epoch, then the first lowest
    loss up to and including the stop (the whole run if it never fires)."""
    for e in range(window - 1, len(loss)):
        recent = loss[e - window + 1:e + 1]
        if (recent[0] - min(recent)) / max(abs(recent[0]), 1e-12) * 100.0 < min_delta_pct:
            return e, first_min(loss, e)
    return None, first_min(loss)


def picks(rows, epoch_lines, epochs):
    """{rule: epoch or None, the rules' objective values, replay stop}, after checking both histories are complete
    (exactly 0..epochs-1) and finite."""
    for what, got in (("valid_full", [r[0] for r in rows]), ("epoch", epoch_lines)):
        if got != list(range(epochs)):
            raise ValueError(f"{what} lines have epochs {got[:3]}...(n={len(got)}), expected 0..{epochs - 1}: "
                             "the run did not finish (timeout or relaunch?)")
    if not all(math.isfinite(v) for r in rows for v in r[1:]):
        raise ValueError("non-finite validation loss in the history")
    ck, wb = [r[1] for r in rows], [r[2] for r in rows]
    out = {"raw": first_min(ck), "replay_r08": None, "replay_stop_epoch": None}
    out["smoothed"], out["smoothed_value"] = smoothed(ck)
    if epochs >= WINDOW:
        out["replay_stop_epoch"], out["replay_r08"] = replay_early_stop(wb)
    return out
