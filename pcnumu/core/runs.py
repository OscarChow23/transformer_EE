"""Where a trial's folder lives (run grouping option A, 20 Nov 2026)."""
import os


def trial_dir(runs_root, trial):
    """Existing flat trials (r05-r09) stay at RUNS_ROOT/<trial>; new ones go to RUNS_ROOT/rNN/<trial>,
    new smoke tests to RUNS_ROOT/smoke/<trial>."""
    flat = os.path.join(runs_root, trial)
    if os.path.isdir(flat):
        return flat
    return os.path.join(runs_root, "smoke" if trial.endswith("-smoke") else trial[:3], trial)
