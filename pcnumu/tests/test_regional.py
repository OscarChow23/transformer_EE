"""Synthetic checks for pcnumu.core.regional: window edges, denominators, ellipse boundary, empty windows.

    python -I pcnumu/tests/test_regional.py      (or pytest)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pcnumu.core import regional as rg  # noqa: E402
from pcnumu.core.metrics import interval, wilson68  # noqa: E402
from pcnumu.core.regional import CUTS, in_window, model_metrics, wkey  # noqa: E402


def test_window_edges_lower_inclusive_upper_exclusive():
    x = np.array([0.4999, 0.5, 0.9999, 1.0, 1.5, 2.5, 3.0, 4.0, 6.0, 60.0])
    assert in_window(x, [0.5, 1.0]).tolist() == [False, True, True] + [False] * 7
    assert in_window(x, [3.0, 6.0]).tolist() == [False] * 6 + [True, True, False, False]
    assert in_window(x, [6.0, None]).tolist() == [False] * 8 + [True, True]  # 6 is overflow


def test_boundaries_each_land_in_exactly_one_partition_cell():
    bias = CUTS["bias_windows"]
    for v in (1.0, 1.5, 2.5, 3.9999):
        assert sum(bool(in_window(np.array([v]), w)[0]) for w in bias) == 1
    assert not any(in_window(np.array([4.0]), w)[0] for w in bias)
    src = CUTS["migration_sources"]
    for v in (4.0, 5.9999, 6.0, 1e3):
        assert sum(bool(in_window(np.array([v]), w)[0]) for w in src) == 1
    for v in (6.0, 10.0, 20.0, 1e3):
        assert sum(bool(in_window(np.array([v]), w)[0]) for w in CUTS["overflow_breakdown"]) == 1


def _metrics(t, p, inside=None):
    t, p = np.asarray(t, float), np.asarray(p, float)
    r = (p - t) / t
    inside = np.zeros(t.size, bool) if inside is None else np.asarray(inside)
    return model_metrics(t, r, inside, p, CUTS)


def test_migration_denominators():
    # true 2 is in no source but lands in D; 5->3 migrates, 5->5 stays above, 7->3.99 migrates, 25->0.5 falls below
    m = _metrics([2.0, 5.0, 5.0, 7.0, 25.0], [2.0, 3.0, 5.0, 3.99, 0.5])
    assert m["N_D|1-4"] == 3  # pred 2, 3, 3.99: N_D counts every true energy, including the true-2 event
    assert (m["N_S|4-6"], m["m_S|4-6"], m["above_D|4-6"]) == (2, 1, 1)
    assert (m["N_S|6-inf"], m["m_S|6-inf"], m["below_D|6-inf"]) == (2, 1, 1)
    assert m["migration_rate|4-6"] == 0.5
    assert np.isclose(m["contribution|4-6"], 1 / 3)
    assert np.isclose(m["contribution|4-6"] + m["contribution|6-inf"], m["contribution|4-inf"])
    assert m["N_S|20-inf"] == 1 and m["m_S|20-inf"] == 0


def test_empty_windows_are_undefined_not_zero():
    m = _metrics([2.0], [2.0])
    assert m["n|0.5-1"] == 0 and np.isnan(m["resolution|0.5-1"]) and np.isnan(m["bias|0.5-1"])
    assert m["ellipse_n|3-6"] == 0 and np.isnan(m["ellipse_fraction|3-6"])
    assert m["N_S|4-6"] == 0 and np.isnan(m["migration_rate|4-6"])
    m = _metrics([5.0], [10.0])  # nothing reconstructed in D
    assert m["N_D|1-4"] == 0 and np.isnan(m["contribution|4-6"])


def test_ellipse_fraction_uses_event_denominator_and_closed_boundary():
    a = b = 22.0
    x = np.array([22.0, 0.0, 30.0, 500.0])  # on the circle, centre, outside, far outside (beyond histogram range)
    y = np.array([0.0, 22.0, 0.0, 0.0])
    inside = x * x / (a * a) + y * y / (b * b) <= 1.0
    assert inside.tolist() == [True, True, False, False]
    m = _metrics([2.0] * 4, [2.0] * 4, inside)
    assert m["ellipse_n|1-3"] == 4 and m["ellipse_fraction|1-3"] == 0.5


def test_interval_counts_undefined_replicates():
    e = interval([np.nan, 1.0, 2.0, 3.0, np.nan])
    assert e["n_valid_reps"] == 3 and e["n_undefined_reps"] == 2
    assert interval([np.nan])["lo68"] is None


def test_wilson_interval():
    assert wilson68(0, 0) is None
    lo, hi = wilson68(0, 100)
    assert lo == 0.0 or abs(lo) < 1e-15
    assert hi > 0  # never a zero-width interval at m = 0
    lo, hi = wilson68(50, 100)
    assert lo < 0.5 < hi


def test_window_keys():
    assert wkey([6.0, None]) == "6-inf" and wkey([0.5, 1.0]) == "0.5-1"


def test_v2_cuts_and_names():
    rg.check_cuts(rg.CUTS_V2)
    try:
        rg.check_cuts(dict(rg.CUTS_V2, reco_bins=[1.0, 2.0, 3.5, 4.0]))  # 3 GeV edge missing
        raise AssertionError("missing headline edge accepted")
    except ValueError:
        pass
    assert rg.parse_key("bias|1-1.5") == dict(metric="bias", weighting="-", source="-", window="1-1.5")
    assert rg.parse_key("contam|osc|4-6|1-1.2")["weighting"] == "osc"
    assert rg.dest_mask(rg.CUTS_V2, [1.0, 3.0]).sum() == 8  # first 8 bins tile [1, 3)


# Hand-worked weighted case: (true, reco, weight)
#   (5, 1.1, 0.5) source 4-6 in 1-1.2   (2, 1.1, 0.1) no source in 1-1.2   (7, 1.1, 2.0) source 6-inf in 1-1.2
#   (5, 2.5, 0.5) source 4-6 in 2.4-3   (2, 3.5, 1.0) no source in 3-4
_T = np.array([5.0, 2.0, 7.0, 5.0, 2.0])
_P = np.array([1.1, 1.1, 1.1, 2.5, 3.5])
_W = np.array([0.5, 0.1, 2.0, 0.5, 1.0])


def _binned():
    pm = rg.raw_bin_counts(_T, _P, rg.CUTS_V2)
    pm.update(rg.binned_migration(_T, _P, _W, rg.CUTS_V2, "osc"))
    return pm


def test_weighted_contam_and_window_totals_by_hand():
    pm, v = _binned(), rg.vkey
    assert np.isclose(pm[v("contam", "osc", "4-6", "1-1.2")], 0.5 / 2.6)
    assert np.isclose(pm[v("contam", "osc", "6-inf", "1-1.2")], 2.0 / 2.6)
    assert np.isclose(pm[v("window", "osc", "4-6", "1-3")], 1.0 / 3.1)       # not the sum of bin fractions
    assert np.isclose(pm[v("window", "osc", "4-inf", "1-3")], 3.0 / 3.1)     # sources add
    assert np.isclose(pm[v("window", "osc", "4-6", "1-4")], 1.0 / 4.1)
    assert (pm[v("k", "-", "4-6", "1-1.2")], pm[v("K", "-", "-", "1-1.2")], pm[v("kS", "-", "4-6", "-")]) == (1, 3, 2)


def test_sparse_and_empty_bins():
    pm = _binned()
    boot = dict(lo68=0.0, hi68=0.0)  # a collapsed bootstrap: must never be what is shown
    d = rg.sparse_display(pm, "osc", "4-6", "1-1.2", boot)  # k = 1 of K = 3: Wilson on raw counts, scaled
    r = 0.5 / (2.6 / 3)
    assert d["band_method"] == "wilson_raw_counts_scaled" and np.allclose(d["band68"], np.array(wilson68(1, 3)) * r)
    d = rg.sparse_display(pm, "osc", "4-6", "3-4", boot)    # k = 0 of K = 1: upper limit, source mean weight 0.5
    assert d["band_method"] == "upper_limit_84" and np.isclose(d["upper84"], (1 - 0.16) * 0.5)
    assert rg.sparse_display(pm, "osc", "4-6", "1.2-1.4", boot)["band_method"] == "undefined"  # K = 0
    t, p = np.array([2.0, 2.0]), np.array([1.1, 1.1])  # no source events anywhere
    pm = rg.raw_bin_counts(t, p, rg.CUTS_V2)
    pm.update(rg.binned_migration(t, p, np.ones(2), rg.CUTS_V2, "unosc"))
    assert np.isclose(rg.sparse_display(pm, "unosc", "4-6", "1-1.2", boot)["upper84"], 1 - 0.16 ** 0.5)


def test_end_to_end_v1_names_unchanged_and_v2_reproduces_v1():
    rng = np.random.default_rng(3)
    t = rng.uniform(0.6, 30.0, 4000)
    events = {}
    for label, s in (("r05", 0.15), ("r06", 0.25)):
        p = t * (1 + rng.normal(0, s, t.size))
        p[p <= 0] = 0.01
        r = (p - t) / t
        events[label] = dict(p=p, r=r, inside=np.abs(r) < 0.2)
    w = dict(unosc=np.ones(t.size), osc=rng.uniform(0, 1, t.size))
    out = {}
    for name, cuts, wts in (("v1", rg.CUTS_V1, None), ("v2", rg.CUTS_V2, w)):
        point = {k: model_metrics(t, e["r"], e["inside"], e["p"], cuts, wts) for k, e in events.items()}
        assert all(c["passed"] for c in rg.count_checks(point, t, cuts)), name
        reps = rg.paired_bootstrap(t, events, 5, 1, cuts, weights=wts)
        res, paired = rg.summarise(point, reps, "r05", cuts)
        json.dumps(dict(results=res, paired=paired), allow_nan=False)
        head = rg.csv_header(cuts)
        assert all(len(row) == len(head) for row in rg.csv_rows(res, "fhc", "3", cuts)), name
        out[name] = (point, res, paired)
    assert all(k.count("|") == 1 for k in out["v1"][0]["r05"])                     # v1 keeps two-part names
    assert rg.csv_header(rg.CUTS_V1)[3:5] == ["metric", "window"]
    problems, n = rg.v1_reproduction(out["v2"][0], out["v1"][1], rg.CUTS_V2)
    assert not problems and n > 0, problems
    broken = {m: {k: v for k, v in r.items() if k != "N_D|1-4"} for m, r in out["v1"][1].items()}
    assert rg.v1_reproduction(out["v2"][0], broken, rg.CUTS_V2)[0]  # a missing v1 key must fail
    hk = rg.vkey("window", "osc", "4-inf", "1-3")
    assert hk in out["v2"][2]["r06"] and not any(k.startswith("contam") for k in out["v2"][2]["r06"])


def test_migration_matrix_bins():
    from pcnumu.eval.compare import MATRIX_EDGES, matrix_counts
    assert MATRIX_EDGES.size == 18 and MATRIX_EDGES[10] == 2.8 and MATRIX_EDGES[11] == 3.0
    h = matrix_counts(np.array([0.5, 1.0, 2.99, 3.0, 6.0, 50.0]), np.array([-1.0, 1.19, 3.49, 5.99, 6.0, 1.0]))
    assert h.sum() == 6 and h[0, 0] == h[1, 1] == h[10, 11] == h[11, 16] == h[17, 17] == h[17, 1] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
