"""Picking a checkpoint epoch after a fixed-length run (code plan sampler-implementation.md, change 6).

Inputs are the full-precision `valid_full` lines that train_LCL prints for sampler and log_valid_full configs:
    Epoch: N, valid_full: checkpoint=<float> weight_block=<float> unweighted=<float>
"""
import math
import re

VALID_FULL = re.compile(r"^Epoch: (\d+), valid_full: checkpoint=(\S+) weight_block=(\S+) unweighted=(\S+)\s*$")
EPOCH_LINE = re.compile(r"^Epoch: (\d+), train_loss: (\S+), valid_loss: (\S+)\s*$")  # as core/data.parse_losses
WINDOW, MIN_DELTA_PCT, TROUGH_PATIENCE = 5, 0.1, 7  # smoothing window, r08 early-stop rule, trough confirmation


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


def trough_after_rise(loss, window=WINDOW, patience=TROUGH_PATIENCE):
    """(epoch, smoothed_value, trigger_epoch) for the first trough on the centred moving-average curve confirmed by
    `patience` consecutive smoothed centres strictly above that running minimum; (None, None, None) if still falling."""
    h = window // 2
    if len(loss) < window + patience:
        return None, None, None
    centres = list(range(h, len(loss) - h))
    vals = [sum(loss[e - h:e + h + 1]) / window for e in centres]
    best_i, best_v = 0, vals[0]
    for i in range(1, len(centres)):
        if vals[i] < best_v:
            best_i, best_v = i, vals[i]
        elif i - best_i >= patience:
            return centres[best_i], best_v, centres[i]
    return None, None, None


def picks(rows, epoch_lines, epochs):
    """{rule: epoch or None, the rules' objective values, replay stop, trough trigger}, after checking both histories
    are complete (exactly 0..epochs-1) and finite."""
    for what, got in (("valid_full", [r[0] for r in rows]), ("epoch", epoch_lines)):
        if got != list(range(epochs)):
            raise ValueError(f"{what} lines have epochs {got[:3]}...(n={len(got)}), expected 0..{epochs - 1}: "
                             "the run did not finish (timeout or relaunch?)")
    if not all(math.isfinite(v) for r in rows for v in r[1:]):
        raise ValueError("non-finite validation loss in the history")
    ck, wb, unw = [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]
    out = {"raw": first_min(ck), "replay_r08": None, "replay_stop_epoch": None}
    out["smoothed"], out["smoothed_value"] = smoothed(ck)
    out["unweighted_smoothed"], out["unweighted_smoothed_value"] = smoothed(unw)
    out["unweighted_smoothed_w7"], out["unweighted_smoothed_w7_value"] = smoothed(unw, window=7)
    out["unweighted_smoothed_w13"], out["unweighted_smoothed_w13_value"] = smoothed(unw, window=13)
    out["unweighted_trough"], out["unweighted_trough_value"], out["unweighted_trough_trigger"] = trough_after_rise(unw)
    if epochs >= WINDOW:
        out["replay_stop_epoch"], out["replay_r08"] = replay_early_stop(wb)
    return out
