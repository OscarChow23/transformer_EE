"""Balanced sampling: training draws events at a per-(sample, energy cell) rate instead of weighting them.

    "sampler": {"target": "edges" | "flat8", "edges": {"1": 5, "2": 6, "3": 8}, "method": "A" | "B2n", "cap": 10}

Rates are expected draws per event per epoch (plan r08-comparisons-20261119, section 3; definitions copied from
pcnumu/studies/20261119_sampler-target-options/target_options.py and 20261120_sampler-trial-spectra/trial_spectra.py).
  flat8   Alex's flat to 8 GeV: each cell drawn in proportion to its width, split equally among the samples present.
  edges   each sample flat in draws per GeV from 1 GeV to its edge, the rate held above it, tails capped.
  A       N draws per epoch with replacement; with "cap", each event's rate is min(lam * rate, cap), total N.
  B2n     every event once plus N extra draws towards the target: 2N draws, cell rate max(1, lam * rate).
"""
import math

import numpy as np
import torch

from transformer_ee.utils.weights import _sample_labels

SAMPLES = (1, 2, 3)
# Alex's cells: <1 GeV, 0.25 GeV to 5 GeV, 0.5 GeV to 8 GeV, >8 GeV; the two tails are sampled as if 0.5 GeV wide.
CELL_LO = np.r_[0.0, np.arange(1, 5, 0.25), np.arange(5, 8, 0.5), 8.0]
CELL_HI = np.r_[1.0, np.arange(1.25, 5.01, 0.25), np.arange(5.5, 8.01, 0.5), np.inf]
WIDTH = np.r_[0.5, np.full(16, 0.25), np.full(6, 0.5), 0.5]
NC = len(WIDTH)
INNER = np.arange(1, NC - 1)  # the 1-8 GeV cells


def _cells(y):
    return np.searchsorted(CELL_LO, np.asarray(y, dtype=np.float64), side="right") - 1


def _labels(s):
    return _sample_labels(s, set(SAMPLES)).astype(np.int64)


def _check_cfg(cfg):
    if cfg.get("target") not in ("edges", "flat8") or cfg.get("method") not in ("A", "B2n"):
        raise ValueError(f"sampler needs target edges|flat8 and method A|B2n, got {cfg}")
    if ("edges" in cfg) != (cfg["target"] == "edges"):
        raise ValueError("sampler: give 'edges' exactly when target is 'edges'")
    if "cap" in cfg and (cfg["method"] != "A" or not 1 <= cfg["cap"] < math.inf):
        raise ValueError("sampler: 'cap' must be finite, at least 1 (else N draws are out of reach), and only with A")
    if "hybrid_beta" in cfg:
        beta = cfg["hybrid_beta"]
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
            raise ValueError(f"sampler: 'hybrid_beta' must be finite in [0, 1], got {beta!r}")
        if cfg["method"] != "B2n":
            raise ValueError("sampler: 'hybrid_beta' is supported with method 'B2n' only")
    if "rate_power" in cfg:
        p = cfg["rate_power"]
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 < p <= 1.0:
            raise ValueError(f"sampler: 'rate_power' must be finite in (0, 1], got {p!r}")
        if cfg["method"] != "B2n":
            raise ValueError("sampler: 'rate_power' is supported with method 'B2n' only")
    if "max_rate" in cfg:
        cap = cfg["max_rate"]
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or not cap > 2.0:
            raise ValueError(f"sampler: 'max_rate' must be finite and > 2.0 (else 2N draws are out of reach), got {cap!r}")
        if cfg["method"] != "B2n":
            raise ValueError("sampler: 'max_rate' is supported with method 'B2n' only")
    b2n_mods = [k for k in ("hybrid_beta", "rate_power", "max_rate") if k in cfg]
    if len(b2n_mods) > 1:
        raise ValueError(f"sampler: B2n modifiers {b2n_mods} are mutually exclusive")
    samples = SAMPLES
    if "merge_samples" in cfg:
        if cfg["merge_samples"] != [[2, 3]] or cfg["target"] != "edges":
            raise ValueError("sampler: merge_samples supports [[2, 3]] with an edges target")
        samples = (1, 23)
    if cfg["target"] == "edges":
        edges = {int(k): float(v) for k, v in cfg["edges"].items()}  # JSON keys are strings
        if set(edges) != set(samples):
            raise ValueError(f"sampler edges must give samples {samples}, got {cfg['edges']}")
        return edges
    return None


def cell_counts(y, s):
    """(3, NC) float64 counts of rows per (sample, cell)."""
    s, c = _labels(s), _cells(y)
    return np.stack([np.bincount(c[s == k], minlength=NC) for k in SAMPLES]).astype(np.float64)


def _solve(f, total):
    """lam with f(lam) = total, f increasing."""
    lo, hi = 0.0, 1.0
    while f(hi) < total:
        hi *= 2
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) < total else (lo, m)
    return 0.5 * (lo + hi)


def _edge_counts(n, edges):
    """Counts in edge order: either S1/S2/S3 or S1/(S2+S3)."""
    return np.stack((n[0], n[1] + n[2])) if 23 in edges else n


def target_rates(n, cfg):
    """Rate of the underlying target (before B2n or cap), total N."""
    n = np.asarray(n, dtype=np.float64)
    edges = _check_cfg(cfg)
    if cfg["target"] == "flat8":
        npop = (n > 0).sum(0)
        p = np.where(n > 0, WIDTH / WIDTH[npop > 0].sum() / np.maximum(npop, 1), 0.0)  # cell probability
        return np.where(n > 0, n.sum() * p / np.maximum(n, 1), 0.0)
    groups = _edge_counts(n, edges)
    r = np.zeros_like(groups)
    nz = np.where(groups > 0, groups, 1)
    for i, k in enumerate(sorted(edges)):
        flat = INNER[CELL_HI[INNER] <= edges[k] + 1e-9]
        if not flat.size or not (groups[i, flat] > 0).all():
            raise ValueError(f"sampler: S{k} has an empty cell below its edge {edges[k]} GeV")
        r[i, flat] = WIDTH[flat] / groups[i, flat]  # one draw per GeV, scaled below
        r[i, :flat[0]] = r[i, flat[0]]
        r[i, flat[-1] + 1:] = r[i, flat[-1]]
        for c in (0, NC - 1):
            r[i, c] = min(r[i, c], WIDTH[c] / nz[i, c])
    if 23 in edges:
        r = r[[0, 1, 1]]
    r[n == 0] = 0.0
    return r * n.sum() / (r * n).sum()


def _rounded_power_rates(r_b2n, n, power):
    """Raise occupied B2n rates r_b2n >= 1 to `power` and rescale excess to exact integer total K = round(sum(r_raw * n))."""
    occ = n > 0
    N = float(n.sum())
    r_raw = np.where(occ, np.power(np.where(occ, r_b2n, 1.0), float(power)), 0.0)
    R = float((r_raw * n).sum())
    K = int(round(R))
    extra = K - int(round(N))
    if extra > 0 and (R - N) > 0.0:
        q_draw = np.where(occ, 1.0 + extra * (r_raw - 1.0) / (R - N), 0.0)
    else:
        q_draw = np.where(occ, 1.0, 0.0)
    return q_draw, K


def rate_table(n, cfg):
    """(3, NC) expected draws per event per epoch for this sampler config."""
    n = np.asarray(n, dtype=np.float64)
    rt, occ, N = target_rates(n, cfg), n > 0, n.sum()
    if cfg["method"] == "B2n":
        if "max_rate" in cfg:
            cap = float(cfg["max_rate"])
            lam = _solve(lambda l: np.where(occ, np.clip(l * rt, 1.0, cap) * n, 0.0).sum(), 2 * N)
            return np.where(occ, np.clip(lam * rt, 1.0, cap), 0.0)
        lam = _solve(lambda l: np.where(occ, np.maximum(n, l * rt * n), 0).sum(), 2 * N)
        r_b2n = np.where(occ, np.maximum(1.0, lam * rt), 0.0)
        if "rate_power" in cfg:
            q_draw, _ = _rounded_power_rates(r_b2n, n, float(cfg["rate_power"]))
            return q_draw
        return r_b2n
    if "cap" in cfg:
        lam = _solve(lambda l: (np.minimum(l * rt, cfg["cap"]) * n).sum(), N)
        return np.minimum(lam * rt, cfg["cap"])
    return rt


def check_rates(n, r, cfg, tol=1e-6):
    """Raise ValueError unless rate table r is the configured sampler's on counts n (plan section 7 invariants)."""
    n = np.asarray(n, dtype=np.float64)
    rt, occ, N = target_rates(n, cfg), n > 0, n.sum()
    close = lambda a, b: np.allclose(a, b, rtol=tol, atol=0)
    bad = []
    if not close((rt * n).sum(), N):
        bad.append("target total is not N")
    if cfg["target"] == "flat8":
        npop = occ.sum(0)
        want = np.where(occ, N * WIDTH / WIDTH[npop > 0].sum() / np.maximum(npop, 1), 0.0)
        if not close(rt * n, want):
            bad.append("flat8: a cell's draws differ from its width-and-occupancy share")
    else:
        edges = _check_cfg(cfg)
        groups = _edge_counts(n, edges)
        group_rt = rt
        if 23 in edges:
            shared = occ[1] & occ[2]
            if not close(r[1, shared], r[2, shared]):
                bad.append("edges: pooled S2 and S3 must have the same occupied-cell rate")
            group_rt = np.stack((rt[0], np.where(occ[1], rt[1], rt[2])))
        lvl = group_rt * groups / WIDTH
        flats = [INNER[CELL_HI[INNER] <= edges[k] + 1e-9] for k in sorted(edges)]
        level = lvl[0, flats[0][0]]
        for i, k in enumerate(sorted(edges)):
            f = flats[i]
            if not close(lvl[i, f], level):
                bad.append(f"edges: S{k} is not flat at the common level inside its range")
            held = np.arange(f[-1] + 1, NC - 1)
            held = held[groups[i, held] > 0]  # an empty cell above the edge correctly has rate 0
            if not close(group_rt[i, held], group_rt[i, f[-1]]):
                bad.append(f"edges: S{k} rate is not held from its edge to 8 GeV")
            for c, near in ((0, f[0]), (NC - 1, f[-1])):
                if groups[i, c] > 0 and not close(group_rt[i, c], min(group_rt[i, near], level * WIDTH[c] / groups[i, c])):
                    bad.append(f"edges: S{k} tail cell {c} is not capped as defined")
    if (r[~occ] != 0).any() or (r < 0).any():
        bad.append("rates must be 0 in empty cells and never negative")
    if cfg["method"] == "B2n":
        if "max_rate" in cfg:
            cap = float(cfg["max_rate"])
            if (r[occ] < 1 - tol).any() or (r[occ] > cap * (1 + tol)).any() or not close((r * n).sum(), 2 * N):
                bad.append("B2n max_rate: rate outside [1, max_rate] or total not 2N")
            interior = occ & (r > 1 + tol) & (r < cap * (1 - tol))
            if interior.any():
                lam = (r / np.where(interior, rt, 1))[interior]
                floored = occ & (r <= 1 + tol)
                capped = occ & (r >= cap * (1 - tol))
                if (not close(lam, lam[0])
                        or (floored.any() and (lam[0] * rt[floored] > 1 + tol).any())
                        or (capped.any() and (lam[0] * rt[capped] < cap * (1 - tol)).any())):
                    bad.append("B2n max_rate: rates are not clip(lam * target, 1, max_rate)")
        elif "rate_power" in cfg:
            p = float(cfg["rate_power"])
            lam0 = _solve(lambda l: np.where(occ, np.maximum(n, l * rt * n), 0).sum(), 2 * N)
            r_b2n = np.where(occ, np.maximum(1.0, lam0 * rt), 0.0)
            r_raw = np.where(occ, np.power(np.where(occ, r_b2n, 1.0), p), 0.0)
            K = int(round(float((r_raw * n).sum())))
            if (r[occ] < 1 - tol).any() or not close((r * n).sum(), K):
                bad.append("B2n rate_power: a rate below 1 or total not K=round(sum(r_b2n**p * n))")
            boosted = occ & (r_raw > 1 + tol)
            unboosted = occ & ~boosted
            if unboosted.any() and not close(r[unboosted], 1.0):
                bad.append("B2n rate_power: unboosted cells must have rate 1")
            if boosted.any():
                scale = (r[boosted] - 1.0) / (r_raw[boosted] - 1.0)
                if not close(scale, scale[0]):
                    bad.append("B2n rate_power: excess (r - 1) is not proportional to (r_b2n**p - 1)")
        else:
            boosted = occ & (r > 1 + tol)
            lam = (r / np.where(boosted, rt, 1))[boosted]
            if (r[occ] < 1 - tol).any() or not close((r * n).sum(), 2 * N):
                bad.append("B2n: a rate below 1, or total not 2N")
            if boosted.any() and (not close(lam, lam[0]) or (lam[0] * rt[occ & ~boosted] > 1 + tol).any()):
                bad.append("B2n: boosted cells are not max(1, lam * target)")
    elif "cap" in cfg:
        free = occ & (r < cfg["cap"] * (1 - tol))
        lam = (r / np.where(free, rt, 1))[free]
        if (r > cfg["cap"] * (1 + tol)).any() or not close((r * n).sum(), N):
            bad.append("cap: a rate above the cap, or total not N")
        if free.any() and (not close(lam, lam[0]) or (lam[0] * rt[occ & ~free] < cfg["cap"] * (1 - tol)).any()):
            bad.append("cap: rates are not min(lam * target, cap)")
    elif not close(r, rt):
        bad.append("A: rates differ from the target")
    if bad:
        raise ValueError("sampler rate check failed: " + "; ".join(bad))


def fit_rates(y, s, cfg):
    """Rate table fitted on the training rows (trueE y, sample s), checked before use."""
    n = cell_counts(y, s)
    r = rate_table(n, cfg)
    check_rates(n, r, cfg)
    return r


def rates_of(table, y, s):
    """Per-event rate for rows (trueE y, sample s); rows in a cell with no training rows get 0."""
    return table[_labels(s) - 1, _cells(y)]


def hybrid_draw_and_weight_tables(table, n, beta):
    """Split a B2n rate table r_full >= 1 into (q_draw, w_draw) with exponent beta in [0, 1]:
      r_raw  = r_full ** beta   (>= 1 on occupied cells)
      K      = round(sum(r_raw * n))   (exact integer epoch length used by BalancedSampler)
      q_draw = 1 + (K - N) * (r_raw - 1) / (sum(r_raw * n) - N)  (exact per-event expected draws)
      w_draw = (K / sum(r_full * n)) * r_full / q_draw
    so sum(q_draw * n) == K, E_draw[w_draw] == 1, and q_draw * w_draw == (K / 2N) * r_full exactly.
    """
    n = np.asarray(n, dtype=np.float64)
    table = np.asarray(table, dtype=np.float64)
    occ = n > 0
    if not occ.any():
        raise ValueError("hybrid_draw_and_weight_tables: no occupied cells")
    if (table[occ] < 1.0 - 1e-9).any():
        raise ValueError("hybrid_draw_and_weight_tables requires B2n rates >= 1 on occupied cells")
    q_draw, K = _rounded_power_rates(table, n, float(beta))
    total_full = float((table * n).sum())
    c = K / total_full
    w_draw = np.where(occ, c * table / np.where(occ, q_draw, 1.0), 0.0)
    if not np.isclose(float((q_draw * n).sum()), K, rtol=1e-12, atol=1e-9):
        raise ValueError("hybrid_draw_and_weight_tables: sum(q_draw * n) != K")
    if not np.isclose(float((q_draw * w_draw * n).sum()) / K, 1.0, rtol=1e-9, atol=0):
        raise ValueError("hybrid_draw_and_weight_tables: expected per-draw weight != 1")
    if not np.allclose(q_draw * w_draw, c * table, rtol=1e-9, atol=0):
        raise ValueError("hybrid_draw_and_weight_tables: q_draw * w_draw != (K / 2N) * r_full")
    return q_draw, w_draw


class BalancedSampler(torch.utils.data.Sampler):
    """Draws each epoch's training indices from per-event rates; keeps every epoch's per-event draw counts."""

    def __init__(self, rates, method, seed):
        self.rates = torch.as_tensor(np.asarray(rates, dtype=np.float64))
        self.method = method
        self.n = len(self.rates)
        self.total_draws = int(round(float(self.rates.sum().item()))) if method == "B2n" else self.n
        if method == "B2n" and self.total_draws < self.n:
            raise ValueError(f"B2n total_draws ({self.total_draws}) < n ({self.n})")
        self.g = torch.Generator().manual_seed(int(seed))  # private: model init and dropout keep the global stream
        self.counts = []  # one uint16 vector of length n per epoch, the draws that were actually trained on

    def __len__(self):
        return self.total_draws

    def __iter__(self):
        if self.method == "B2n":  # every event once, plus (total_draws - n) extra draws on excess: expected draws = rate
            extra = self.total_draws - self.n
            if extra > 0:
                idx = torch.cat([torch.arange(self.n), torch.multinomial(self.rates - 1, extra, True, generator=self.g)])
            else:
                idx = torch.arange(self.n)
            idx = idx[torch.randperm(len(idx), generator=self.g)]
        else:
            idx = torch.multinomial(self.rates, self.n, True, generator=self.g)
        idx = idx.numpy()
        c = np.bincount(idx, minlength=self.n)
        assert c.sum() == len(self) and c.max() < 2 ** 16
        self.counts.append(c.astype(np.uint16))
        print(f"sampler epoch {len(self.counts) - 1}: most draws of one event {c.max()}, "
              f"distinct events {(c > 0).mean():.1%}")
        return iter(idx.tolist())


def matched_weights(table, y, s):
    """Validation weights matched to the sampler: rate, scaled to mean 1 over these rows (float32, the weight dtype)."""
    r = rates_of(table, y, s)
    if not math.isfinite(r.mean()) or r.mean() <= 0:
        raise ValueError("sampler: matched validation weights have no positive mean")
    return (r / r.mean()).astype(np.float32)
