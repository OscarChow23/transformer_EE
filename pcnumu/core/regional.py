"""Regional comparison: windows, migration counts and paired bootstrap for models on the same test events.

Windows are on true trueE, lower-inclusive and upper-exclusive (None = no upper edge).
  resolution / bias      stats() of r_nu in each true-energy window
  ellipse fraction       per-event membership of (100 r_nu, 100 r_mu) in the frozen ellipse
  migration into D       D = reconstructed trueE in [1, 4); for each true source S:
                         m_S = #(S and D), rate = m_S / N_S, contribution = m_S / N_D
N_D counts every reconstructed-D event of any true energy, so it depends on the model.
Values are fractions; displays multiply by 100. Undefined values are NaN, never 0.

Cut sets: CUTS_V1 (= CUTS, the 16 Nov pilot) and CUTS_V2 (17-18 Nov plan,
pcnumu-analysis/plans/regional-comparison-v2-20261117/implementation-plan.md). CUTS_V2 keeps every v1
migration key, so the v1 [1, 4) block is computed unchanged inside a v2 run, and adds fine
reconstructed-energy bins (`reco_bins`) for, per true source S and reco bin b, with event weights w
(1 = "unosc", P(nu_mu -> nu_mu) = "osc"):
  contam  = m_b,S / N_b             share of reco bin b that truly came from S
  window  = sum_b m_b,S / sum_b N_b over a reco window (headline [1, 3), legacy [1, 4))
plus raw (unweighted) counts k_b,S, K_b, k_S that decide how sparse bins are displayed.

Metric names: v1 quantities keep two-part names "metric|window"; v2 binned quantities use four-part
names "metric|weighting|source|window" ("-" = unused field). Read names only through parse_key().
"""
import numpy as np

from pcnumu.core.metrics import WINDOW, interval, stats, wilson68

INF = float("inf")
CUTS_V1 = CUTS = dict(
    units="GeV",
    convention="lower-inclusive, upper-exclusive; null upper edge = no upper limit",
    selection_variable="true trueE (source CSV, Float64); reconstructed = pred_trueE",
    resolution_windows=[[1.0, 3.0], [3.0, 6.0], [0.5, 1.0]],  # plot order: the third bar is [0.5, 1)
    bias_windows=[[1.0, 1.5], [1.5, 2.5], [2.5, 4.0]],
    ellipse_windows=[[1.0, 3.0], [3.0, 6.0]],
    migration_sources=[[4.0, 6.0], [6.0, None]],
    overflow_breakdown=[[6.0, 10.0], [10.0, 20.0], [20.0, None]],
    migration_all=[4.0, None],
    reco_destination=[1.0, 4.0],
    legacy_window=dict(lo=WINDOW[0], hi=WINDOW[1], upper_inclusive=True),
)
CUTS_V2 = dict(
    CUTS_V1,
    resolution_windows=[[1.0, 3.0], [3.0, 6.0]],
    bias_windows=[[1.0, 1.5], [1.5, 2.5], [2.5, 3.0], [3.0, 6.0]],
    reco_bins=[1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 3.0, 4.0],  # edges 1, 3 and 4 are required
    headline_destination=[1.0, 3.0],
    legacy_destination=[1.0, 4.0],
    oscillation="asimov_z",
)
CUT_SETS = {"v1": CUTS_V1, "v2": CUTS_V2}
LOW_COUNT = 10  # migration numerators below this are flagged as bootstrap-limited
LEGACY_ATOL = 1e-12
PAIRED_METRICS = ("bias", "resolution", "ellipse_fraction", "migration_rate", "contribution")
CL84_ZERO = 0.16  # one-sided 84% upper limit for 0 observed: 1 - 0.16**(1/n), the upper edge of a central 68%
NAME_FIELDS = ("metric", "weighting", "source", "window")


def parse_key(k):
    """{'metric', 'weighting', 'source', 'window'} of a metric name; two-part v1 names get '-' fields."""
    parts = k.split("|")
    if len(parts) == 2:
        return dict(metric=parts[0], weighting="-", source="-", window=parts[1])
    if len(parts) == 4:
        return dict(zip(NAME_FIELDS, parts))
    raise ValueError(f"metric name {k!r} has {len(parts)} fields; expected 2 or 4")


def vkey(metric, weighting="-", source="-", window="-"):
    """Four-part v2 metric name."""
    return f"{metric}|{weighting}|{source}|{window}"


def edges(w):
    return float(w[0]), (INF if w[1] is None else float(w[1]))


def wkey(w):
    lo, hi = edges(w)
    return f"{lo:g}-{'inf' if hi == INF else f'{hi:g}'}"


def in_window(x, w):
    lo, hi = edges(w)
    return (x >= lo) & (x < hi)


def stat_windows(cuts=CUTS):
    out = []
    for w in cuts["resolution_windows"] + cuts["bias_windows"]:
        if w not in out:
            out.append(w)
    return out


def source_windows(cuts=CUTS):
    return cuts["migration_sources"] + cuts["overflow_breakdown"] + [cuts["migration_all"]]


def has_bins(cuts):
    return "reco_bins" in cuts


def reco_bin_windows(cuts):
    e = cuts["reco_bins"]
    return [[e[i], e[i + 1]] for i in range(len(e) - 1)]


def dest_mask(cuts, dest):
    """Boolean mask over reco bins that tile the destination window exactly (checked by check_cuts)."""
    e = np.asarray(cuts["reco_bins"], float)
    lo, hi = edges(dest)
    return (e[:-1] >= lo) & (e[1:] <= hi)


def destinations(cuts):
    return [cuts["headline_destination"], cuts["legacy_destination"]]


def check_cuts(cuts):
    """Raise if a cut set with reco bins is inconsistent (edges must include each destination's edges)."""
    if not has_bins(cuts):
        return
    e = np.asarray(cuts["reco_bins"], float)
    if e.size < 2 or np.any(np.diff(e) <= 0):
        raise ValueError("reco_bins must be strictly increasing with at least two edges")
    for d in destinations(cuts):
        lo, hi = edges(d)
        if lo not in e or hi not in e:
            raise ValueError(f"reco_bins must contain the destination edges {lo:g} and {hi:g}")
    if list(cuts["legacy_destination"]) != list(cuts["reco_destination"]):
        raise ValueError("legacy_destination must equal the v1 reco_destination")


def binned_migration(t, p, w, cuts, weighting):
    """Fine-binned migration of each true source into the reco bins, for one weighting.

    t, p, w: aligned true energy, reconstructed energy, event weight. Returns a flat dict of four-part
    names: weighted sums m, N, NS; contam; window totals for each destination and source (and for all
    sources together, under the migration_all key)."""
    e = np.asarray(cuts["reco_bins"], float)
    nb = e.size - 1
    bins = [wkey(bw) for bw in reco_bin_windows(cuts)]
    b = np.digitize(p, e) - 1                    # bin i holds e[i] <= p < e[i+1]
    ok = (b >= 0) & (b < nb)
    N = np.bincount(b[ok], weights=w[ok], minlength=nb)
    out = {}
    for i, bk in enumerate(bins):
        out[vkey("N", weighting, "-", bk)] = float(N[i])
    m_by_src = {}
    for S in cuts["migration_sources"]:
        sk = wkey(S)
        src = in_window(t, S)
        sel = ok & src
        m = np.bincount(b[sel], weights=w[sel], minlength=nb)
        n_s = float(w[src].sum())
        m_by_src[sk] = m
        out[vkey("NS", weighting, sk, "-")] = n_s
        for i, bk in enumerate(bins):
            out[vkey("m", weighting, sk, bk)] = float(m[i])
            out[vkey("contam", weighting, sk, bk)] = float(m[i] / N[i]) if N[i] > 0 else np.nan
    all_k = wkey(cuts["migration_all"])
    for d in destinations(cuts):
        mask, dk = dest_mask(cuts, d), wkey(d)
        den = float(N[mask].sum())
        num_all = 0.0
        for sk, m in m_by_src.items():
            num = float(m[mask].sum())
            num_all += num
            out[vkey("window", weighting, sk, dk)] = num / den if den > 0 else np.nan
        out[vkey("window", weighting, all_k, dk)] = num_all / den if den > 0 else np.nan
    return out


def raw_bin_counts(t, p, cuts):
    """Unweighted counts that decide how sparse bins are shown: k (source in bin), K (bin), kS (source),
    and the same summed over each destination window (kwin, Kwin)."""
    e = np.asarray(cuts["reco_bins"], float)
    nb = e.size - 1
    bins = [wkey(bw) for bw in reco_bin_windows(cuts)]
    b = np.digitize(p, e) - 1
    ok = (b >= 0) & (b < nb)
    K = np.bincount(b[ok], minlength=nb)
    out = {vkey("K", "-", "-", bk): int(K[i]) for i, bk in enumerate(bins)}
    ks = {}
    for S in cuts["migration_sources"]:
        sk = wkey(S)
        src = in_window(t, S)
        k = np.bincount(b[ok & src], minlength=nb)
        ks[sk] = k
        out[vkey("kS", "-", sk, "-")] = int(src.sum())
        for i, bk in enumerate(bins):
            out[vkey("k", "-", sk, bk)] = int(k[i])
    all_k = wkey(cuts["migration_all"])
    for d in destinations(cuts):
        mask, dk = dest_mask(cuts, d), wkey(d)
        out[vkey("Kwin", "-", "-", dk)] = int(K[mask].sum())
        for sk, k in ks.items():
            out[vkey("kwin", "-", sk, dk)] = int(k[mask].sum())
        out[vkey("kwin", "-", all_k, dk)] = int(sum(k[mask].sum() for k in ks.values()))
    return out


def model_metrics(t, r, inside, p, cuts=CUTS, weights=None):
    """Flat {name: scalar} for one model. t, r, inside, p are aligned event arrays
    (true trueE, r_nu, ellipse membership, pred_trueE). With a cut set that has reco_bins, `weights`
    maps a weighting name ("unosc", "osc", ...) to per-event weights aligned with t, and the binned v2
    quantities are added for each."""
    m = {}
    for w in stat_windows(cuts):
        s = stats(r[in_window(t, w)])
        k = wkey(w)
        m[f"n|{k}"] = s["n"]
        m[f"bias|{k}"] = float(s["bias"])
        m[f"resolution|{k}"] = float(s["res"])
    for w in cuts["ellipse_windows"]:
        sel = in_window(t, w)
        n, k = int(sel.sum()), wkey(w)
        m[f"ellipse_n|{k}"] = n
        m[f"ellipse_inside|{k}"] = int(inside[sel].sum())
        m[f"ellipse_fraction|{k}"] = float(inside[sel].mean()) if n else np.nan
    dest = in_window(p, cuts["reco_destination"])
    n_d = int(dest.sum())
    m[f"N_D|{wkey(cuts['reco_destination'])}"] = n_d
    lo_d, hi_d = edges(cuts["reco_destination"])
    for w in source_windows(cuts):
        src, k = in_window(t, w), wkey(w)
        n_s, m_s = int(src.sum()), int((src & dest).sum())
        m[f"N_S|{k}"] = n_s
        m[f"m_S|{k}"] = m_s
        m[f"below_D|{k}"] = int((src & (p < lo_d)).sum())
        m[f"above_D|{k}"] = int((src & (p >= hi_d)).sum())
        m[f"migration_rate|{k}"] = m_s / n_s if n_s else np.nan
        m[f"contribution|{k}"] = m_s / n_d if n_d else np.nan
    if has_bins(cuts):
        if not weights:
            raise ValueError("a cut set with reco_bins needs per-event weights (at least 'unosc')")
        m.update(raw_bin_counts(t, p, cuts))
        for name, w in weights.items():
            m.update(binned_migration(t, p, np.asarray(w, float), cuts, name))
    return m


def paired_bootstrap(t, events, n_boot, seed, cuts=CUTS, progress=None, weights=None):
    """Replicates of model_metrics for every model, resampling the same events for all models.

    events = {label: dict(r=..., inside=..., p=...)} aligned with t. weights = {name: array aligned with t}
    or None; a resampled event keeps its weight (weights depend on true energy only).
    Returns {label: {key: array}}.
    """
    rng = np.random.default_rng(seed)
    keys = None
    reps = {}
    for i in range(n_boot):
        idx = rng.integers(0, t.size, t.size)
        tb = t[idx]
        wb = {name: np.asarray(w)[idx] for name, w in weights.items()} if weights else None
        for label, e in events.items():
            mb = model_metrics(tb, e["r"][idx], e["inside"][idx], e["p"][idx], cuts, wb)
            if keys is None:
                keys = list(mb)
            if label not in reps:
                reps[label] = {k: np.empty(n_boot) for k in keys}
            for k in keys:
                reps[label][k][i] = mb[k]
        if progress and (i + 1) % 100 == 0:
            progress(i + 1)
    return reps


def csv_header(cuts):
    """summary.csv columns: v1 keeps its two name columns; a v2 run writes all four name fields."""
    names = list(NAME_FIELDS) if has_bins(cuts) else ["metric", "window"]
    return ["horn", "sample", "model"] + names + ["value", "lo68", "hi68", "n_undefined_reps"]


def csv_rows(results, horn, sample, cuts):
    """summary.csv rows, names split through parse_key (v1 rows are identical to the 16 Nov writer)."""
    rows = []
    for label, res in results.items():
        for k, e in res.items():
            f = parse_key(k)
            names = [f[x] for x in NAME_FIELDS] if has_bins(cuts) else [f["metric"], f["window"]]
            rows.append([horn, sample, label] + names + [e["value"], e["lo68"], e["hi68"], e["n_undefined_reps"]])
    return rows


def jnum(v):
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return v if np.isfinite(v) else None


def upper84_zero(n):
    """One-sided 84% upper limit on a fraction when 0 of n are observed (Clopper-Pearson); None if n == 0."""
    return None if n == 0 else 1.0 - CL84_ZERO ** (1.0 / n)


def sparse_display(pm, weighting, sk, bk, boot):
    """How a bin's contam is shown, from raw counts: bootstrap band (k >= LOW_COUNT), Wilson band on the
    raw counts scaled to the weighted fraction (1 <= k < LOW_COUNT), or an 84% upper limit (k = 0).
    Scale r = (m/k) / (N/K): mean weight of the bin's source events over mean weight of the bin; with k = 0
    the source's overall mean weight NS/kS stands in for m/k."""
    k, n = pm[vkey("k", "-", sk, bk)], pm[vkey("K", "-", "-", bk)]
    kS = pm[vkey("kS", "-", sk, "-")]
    m, N, NS = pm[vkey("m", weighting, sk, bk)], pm[vkey("N", weighting, "-", bk)], pm[vkey("NS", weighting, sk, "-")]
    if k:
        r = (m / k) / (N / n) if n and N > 0 else None
    elif kS:
        r = (NS / kS) / (N / n) if n and N > 0 else None
    else:  # no source events anywhere: only unit weights need no source mean weight
        r = 1.0 if weighting == "unosc" and n else None
    if r is None:
        return dict(k=k, n=n, band_method="undefined", band68=None, upper84=None, bootstrap_limited=True)
    out = dict(k=k, n=n, scale=r, bootstrap_limited=bool(k < LOW_COUNT))
    if k >= LOW_COUNT:
        out.update(band_method="bootstrap", band68=[boot["lo68"], boot["hi68"]], upper84=None)
    elif k > 0:
        lo, hi = wilson68(k, n)
        out.update(band_method="wilson_raw_counts_scaled", band68=[lo * r, hi * r], upper84=None)
    else:
        out.update(band_method="upper_limit_84", band68=None, upper84=upper84_zero(n) * r)
    return out


def summarise(point, reps, reference, cuts=CUTS):
    """Point values with 68% intervals per model, plus paired differences against the reference model.

    v1 names behave exactly as before. v2 contam names also carry how they are shown (sparse_display);
    window totals carry their raw counts. Paired differences: v1's PAIRED_METRICS, and in v2 only the
    headline-window totals ("unosc" and "osc")."""
    dk = wkey(cuts["reco_destination"])
    head = wkey(cuts["headline_destination"]) if has_bins(cuts) else None
    results, paired = {}, {}
    for label in point:
        results[label], paired[label] = {}, {}
        pm = point[label]
        for k, v in pm.items():
            entry = dict(value=jnum(v), **interval(reps[label][k]))
            f = parse_key(k)
            metric, win = f["metric"], f["window"]
            two_part = k.count("|") == 1
            if two_part and metric in ("migration_rate", "contribution"):
                m_s = pm[f"m_S|{win}"]
                n = pm[f"N_S|{win}"] if metric == "migration_rate" else pm[f"N_D|{dk}"]
                entry.update(numerator=m_s, denominator=n, binomial68_wilson=wilson68(m_s, n),
                             binomial_note=None if metric == "migration_rate" else "conditional on observed N_D",
                             bootstrap_limited=bool(m_s < LOW_COUNT or m_s == n))
            elif metric == "contam":
                entry.update(sparse_display(pm, f["weighting"], f["source"], win, entry))
            elif metric == "window":
                kw = pm[vkey("kwin", "-", f["source"], win)]
                entry.update(k=kw, n=pm[vkey("Kwin", "-", "-", win)], bootstrap_limited=bool(kw < LOW_COUNT))
            results[label][k] = entry
            if label == reference:
                continue
            if (two_part and metric in PAIRED_METRICS) or \
                    (metric == "window" and win == head and f["weighting"] in ("unosc", "osc")):
                d = pm[k] - point[reference][k]
                paired[label][k] = dict(value=jnum(d), **interval(reps[label][k] - reps[reference][k]))
    return results, paired


def binned_count_problems(m, cuts):
    """v2 identity for one model: the fine bins over the legacy destination reproduce v1's N_D and m_S."""
    legacy = [wkey(bw) for bw, inside in zip(reco_bin_windows(cuts), dest_mask(cuts, cuts["legacy_destination"]))
              if inside]
    bad = []
    if sum(m[vkey("K", "-", "-", bk)] for bk in legacy) != m[f"N_D|{wkey(cuts['reco_destination'])}"]:
        bad.append("fine bins over the legacy destination do not sum to v1 N_D")
    for S in cuts["migration_sources"]:
        if sum(m[vkey("k", "-", wkey(S), bk)] for bk in legacy) != m[f"m_S|{wkey(S)}"]:
            bad.append(f"fine bins over the legacy destination do not sum to v1 m_S for {wkey(S)}")
    return bad


def v1_reproduction(point, v1_results, cuts):
    """Compare a v2 run's point values with a v1 summary's results, exactly.

    Every two-part name present in both must have the identical stored value, and the unoscillated
    legacy-window totals must equal v1's `contribution`. Returns (problems, number of values compared)."""
    legacy = ("N_D", "N_S", "m_S", "below_D", "above_D", "migration_rate", "contribution")
    block = lambda d: {k for k in d if k.count("|") == 1 and k.split("|")[0] in legacy}  # noqa: E731
    problems, n = [], 0
    for label, m in point.items():
        old = v1_results.get(label)
        if old is None:
            problems.append(f"{label}: missing from the v1 summary")
            continue
        if block(m) != block(old):  # a missing key must fail, not shrink the comparison
            problems.append(f"{label}: legacy migration keys differ: {sorted(block(m) ^ block(old))}")
        for k in m:
            if k.count("|") == 1 and k in old:
                n += 1
                if jnum(m[k]) != old[k]["value"]:
                    problems.append(f"{label} {k}: v2 {jnum(m[k])!r} != v1 {old[k]['value']!r}")
        if has_bins(cuts):
            lk = wkey(cuts["legacy_destination"])
            for S in cuts["migration_sources"] + [cuts["migration_all"]]:
                sk = wkey(S)
                n += 1
                a, b = jnum(m[vkey("window", "unosc", sk, lk)]), old[f"contribution|{sk}"]["value"]
                if a != b:
                    problems.append(f"{label} legacy window {sk}: v2 {a!r} != v1 contribution {b!r}")
    return problems, n


def empty_bin_warnings(point, cuts):
    """Reco bins with no events for a model: the bin is undefined for that model (a warning, not a failure)."""
    if not has_bins(cuts):
        return []
    out = []
    for label, m in point.items():
        for bw in reco_bin_windows(cuts):
            if m[vkey("K", "-", "-", wkey(bw))] == 0:
                out.append(f"{label}: reco bin {wkey(bw)} has no events")
    return out


def count_checks(point, t, cuts=CUTS):
    """Pilot check 3: count identities that must hold exactly for every model."""
    out = []
    dk = wkey(cuts["reco_destination"])
    src_keys = [wkey(w) for w in cuts["migration_sources"]]
    brk_keys = [wkey(w) for w in cuts["overflow_breakdown"]]
    all_k, over_k = wkey(cuts["migration_all"]), wkey(cuts["migration_sources"][1])
    bias_keys = [wkey(w) for w in cuts["bias_windows"]]
    span = [cuts["bias_windows"][0][0], cuts["bias_windows"][-1][1]]
    n_span = int(in_window(t, span).sum())
    for label, m in point.items():
        bad = []
        for w in source_windows(cuts):
            k = wkey(w)
            if not (0 <= m[f"m_S|{k}"] <= m[f"N_S|{k}"] and m[f"m_S|{k}"] <= m[f"N_D|{dk}"]):
                bad.append(f"bounds {k}")
            if m[f"m_S|{k}"] + m[f"below_D|{k}"] + m[f"above_D|{k}"] != m[f"N_S|{k}"]:
                bad.append(f"below+in+above != N_S for {k}")
        for q in ("m_S", "N_S"):
            if sum(m[f"{q}|{k}"] for k in src_keys) != m[f"{q}|{all_k}"]:
                bad.append(f"sources do not sum to >=4 for {q}")
            if sum(m[f"{q}|{k}"] for k in brk_keys) != m[f"{q}|{over_k}"]:
                bad.append(f"overflow breakdown does not sum for {q}")
        if m[f"N_D|{dk}"] and not np.isclose(sum(m[f"contribution|{k}"] for k in src_keys),
                                             m[f"contribution|{all_k}"], rtol=0, atol=1e-12):
            bad.append("contributions do not add to the >=4 contribution")
        if m[f"N_D|{dk}"] and not np.isclose(sum(m[f"contribution|{k}"] for k in brk_keys),
                                             m[f"contribution|{over_k}"], rtol=0, atol=1e-12):
            bad.append("overflow breakdown contributions do not add")
        if sum(m[f"n|{k}"] for k in bias_keys) != n_span:
            bad.append(f"bias windows do not partition [{span[0]:g}, {span[1]:g})")
        if has_bins(cuts):
            bad += binned_count_problems(m, cuts)
        out.append(dict(name=f"3 counts {label}", passed=not bad, detail=bad or "ok"))
    labels = list(point)
    common = [k for k in point[labels[0]] if parse_key(k)["metric"] in ("n", "ellipse_n", "N_S", "kS", "NS")]
    diff = [k for k in common if any(point[x][k] != point[labels[0]][k] for x in labels[1:])]
    out.append(dict(name="3 true-source and window counts match across models", passed=not diff, detail=diff or "ok"))
    return out
