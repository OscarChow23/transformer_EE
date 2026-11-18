"""Three-flavour nu_mu (and anti-nu_mu) survival probability in constant-density matter.

    from pcnumu.core import oscillation as osc
    w = osc.p_mumu(E_true_gev, osc.ASIMOV_Z, antineutrino=(horn == "rhc"))   # one weight per event

Method (PDG conventions): U = R23 . U13(delta) . R12 with U_e3 = s13 exp(-i delta); flavour-basis
Hamiltonian H = U diag(0, dm21, dm31) U^dagger / 2E + diag(V, 0, 0), V = sqrt(2) G_F N_e
= 7.63e-14 eV * Y_e * rho[g/cm^3]; antineutrinos use U* and -V. The evolution S = exp(-i H L) comes from
one batched numpy.linalg.eigh over an (N, 3, 3) stack, evaluated directly for every energy (no grid, no
interpolation). S[n, beta, alpha] is the amplitude alpha -> beta at energy n; flavour order (e, mu, tau).

Units: E in GeV on input (converted to eV), L in km (converted to 1/eV), mass splittings in eV^2.
This module only computes probabilities; it never reads or writes data.
"""
import numpy as np

KM_TO_INV_EV = 5.067730716e9      # 1 km in eV^-1 (hbar c = 1.973269804e-7 eV m)
MATTER_EV_PER_GCM3 = 7.63e-14     # sqrt(2) G_F N_A in eV per (g/cm^3), multiplied by Y_e
GEV = 1e9

# NOvA 2024 v8 best fit, as labelled "Asimov Z" in novasoft Calcs.cxx (line 147), with the defaults of
# line 23 for the solar parameters, theta13, baseline and density. Read by Oscar on the GPVM, 17 Nov 2026.
ASIMOV_Z = dict(
    name="Asimov Z",
    source="novasoft Calcs.cxx line 147 ('NOvA 2024 v8 best fit'); defaults from line 23; read 2026-11-17",
    dm32=2.44e-3, dm21=7.53e-5, ss23=0.55, ss12=0.307, ss2th13=0.0851, dcp=0.87 * np.pi,
    L_km=810.0, rho=2.74, ye=0.5,
)
PARAM_KEYS = ("dm32", "dm21", "ss23", "ss12", "ss2th13", "dcp", "L_km", "rho", "ye")


def with_params(base, **changes):
    """Copy of a parameter set with some values changed (name records the change)."""
    unknown = set(changes) - set(PARAM_KEYS)
    if unknown:
        raise KeyError(f"unknown oscillation parameters: {sorted(unknown)}")
    tag = ", ".join(f"{k}={v:g}" for k, v in changes.items())
    return {**base, **changes, "name": f"{base['name']} with {tag}"}


def pmns(par):
    """3x3 PMNS matrix (PDG parameterisation)."""
    t12 = np.arcsin(np.sqrt(par["ss12"]))
    t23 = np.arcsin(np.sqrt(par["ss23"]))
    t13 = 0.5 * np.arcsin(np.sqrt(par["ss2th13"]))
    c12, s12 = np.cos(t12), np.sin(t12)
    c23, s23 = np.cos(t23), np.sin(t23)
    c13, s13 = np.cos(t13), np.sin(t13)
    ph = np.exp(-1j * par["dcp"])
    r23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]], complex)
    u13 = np.array([[c13, 0, s13 * ph], [0, 1, 0], [-s13 * np.conj(ph), 0, c13]], complex)
    r12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]], complex)
    return r23 @ u13 @ r12


def _energies(E_gev):
    E = np.asarray(E_gev, dtype=float).reshape(-1)
    if E.size and (not np.all(np.isfinite(E)) or np.any(E <= 0)):
        raise ValueError("oscillation energies must be finite and positive")
    return E


def hamiltonian(E_gev, par, antineutrino=False, matter=True):
    """Flavour-basis Hamiltonian in eV, shape (N, 3, 3)."""
    E = _energies(E_gev)
    U = pmns(par)
    if antineutrino:
        U = U.conj()
    dm31 = par["dm32"] + par["dm21"]
    M = U @ np.diag([0.0, par["dm21"], dm31]).astype(complex) @ U.conj().T      # eV^2
    H = M[None, :, :] / (2.0 * E * GEV)[:, None, None]
    if matter:
        V = MATTER_EV_PER_GCM3 * par["ye"] * par["rho"]
        H[:, 0, 0] += -V if antineutrino else V
    return H


def amplitude_matrix(E_gev, par, antineutrino=False, matter=True):
    """S = exp(-i H L) per energy, shape (N, 3, 3); S[n, beta, alpha] is the amplitude alpha -> beta."""
    H = hamiltonian(E_gev, par, antineutrino, matter)
    w, v = np.linalg.eigh(H)                                   # batched over the first axis
    phase = np.exp(-1j * w * par["L_km"] * KM_TO_INV_EV)       # (N, 3)
    return (v * phase[:, None, :]) @ np.conj(np.swapaxes(v, -1, -2))


def p_mumu(E_gev, par=ASIMOV_Z, antineutrino=False, matter=True, chunk=200_000):
    """P(nu_mu -> nu_mu) (or the antineutrino one) at each energy, evaluated directly in chunks."""
    E = _energies(E_gev)
    out = np.empty(E.size)
    for i in range(0, E.size, chunk):
        S = amplitude_matrix(E[i:i + chunk], par, antineutrino, matter)
        out[i:i + chunk] = np.abs(S[:, 1, 1]) ** 2
    return out


def describe(par, antineutrino, matter=True):
    """Provenance record for summary files."""
    return dict(params={k: float(par[k]) for k in PARAM_KEYS}, name=par["name"], source=par.get("source", ""),
                channel="anti-nu_mu -> anti-nu_mu" if antineutrino else "nu_mu -> nu_mu",
                method="3-flavour, constant-density matter, exact batched diagonalisation per event"
                if matter else "3-flavour vacuum, exact batched diagonalisation per event",
                ordering="normal" if par["dm32"] > 0 else "inverted",
                constants=dict(km_to_inv_eV=KM_TO_INV_EV, matter_eV_per_gcm3=MATTER_EV_PER_GCM3))
