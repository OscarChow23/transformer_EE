"""Checks for pcnumu.core.oscillation.

    python -I pcnumu/tests/test_oscillation.py      (or pytest)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pcnumu.core import oscillation as osc  # noqa: E402

Z = osc.ASIMOV_Z
E = np.geomspace(0.3, 100.0, 60)


def test_unitarity():
    for anti in (False, True):
        for matter in (False, True):
            S = osc.amplitude_matrix(E, Z, anti, matter)
            assert np.allclose((np.abs(S[:, :, 1]) ** 2).sum(axis=1), 1.0, atol=1e-10)


def test_two_flavour_limit():
    par = osc.with_params(Z, ss2th13=0.0, dm21=0.0)
    phase = par["dm32"] * par["L_km"] * osc.KM_TO_INV_EV / (4 * E * osc.GEV)
    expect = 1 - 4 * par["ss23"] * (1 - par["ss23"]) * np.sin(phase) ** 2
    assert np.allclose(osc.p_mumu(E, par, matter=False), expect, atol=1e-10)


def test_matter_to_vacuum_and_nu_equals_nubar_without_cp():
    assert np.allclose(osc.p_mumu(E, osc.with_params(Z, rho=0.0)), osc.p_mumu(E, Z, matter=False), atol=1e-12)
    par = osc.with_params(Z, dcp=0.0)
    assert np.allclose(osc.p_mumu(E, par, matter=False), osc.p_mumu(E, par, True, matter=False), atol=1e-12)


def test_asimov_z_values():
    assert np.allclose(osc.p_mumu(np.array([4.0, 6.0, 10.0])), [0.655, 0.835, 0.938], atol=1e-3)  # prototype
    e = np.linspace(1.3, 2.0, 701)
    p = osc.p_mumu(e)
    assert 1.5 < e[p.argmin()] < 1.7 and p.min() < 0.01


def test_batched_equals_single_and_bad_energies_raise():
    e = np.array([0.42, 1.6, 3.0, 73.5])
    assert np.allclose(osc.p_mumu(e, chunk=3), [osc.p_mumu(np.array([x]))[0] for x in e], atol=1e-12)
    for bad in (0.0, -1.0, np.nan):
        try:
            osc.p_mumu(np.array([bad]))
        except ValueError:
            continue
        raise AssertionError(f"energy {bad} accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
