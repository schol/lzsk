"""LZSK: CEvNS recoil probabilities in xenon for monochromatic neutrino fluences.

Standard-model CEvNS (vector part only; the small axial contribution from
129Xe/131Xe is neglected) on natural xenon, with a Helm (default) or
Klein-Nystrand nuclear form factor.

Units: energies in MeV unless the name says keV, fluence in nu/cm^2,
cross sections in cm^2.
"""
import numpy as np

# ---------------------------------------------------------------- constants
GF = 1.1663787e-11          # Fermi constant [MeV^-2]
HBARC_MEV_CM = 1.97326980e-11   # hbar*c [MeV cm]
HBARC_MEV_FM = 197.326980       # hbar*c [MeV fm]
AMU_MEV = 931.49410242      # atomic mass unit [MeV]
N_A = 6.02214076e23
SIN2W = 0.23857             # low-Q^2 weak mixing angle (MS-bar running value)

# Natural xenon: (A, abundance) -- IUPAC isotopic composition
XE_Z = 54
XE_ISOTOPES = [
    (124, 0.000952), (126, 0.000890), (128, 0.019102), (129, 0.264006),
    (130, 0.040710), (131, 0.212324), (132, 0.269086), (134, 0.104357),
    (136, 0.088573),
]
XE_MOLAR_MASS = 131.293     # g/mol


# ------------------------------------------------------------ form factors
def helm_ff(q_mev, A, s_fm=0.9, a_fm=0.52):
    """Helm form factor with the Lewin-Smith radius parameterisation."""
    q = np.asarray(q_mev, dtype=float) / HBARC_MEV_FM          # fm^-1
    c = 1.23 * A ** (1.0 / 3.0) - 0.60
    r_n = np.sqrt(c**2 + (7.0 / 3.0) * np.pi**2 * a_fm**2 - 5.0 * s_fm**2)
    x = q * r_n
    with np.errstate(invalid="ignore", divide="ignore"):
        j1 = np.sin(x) / x**2 - np.cos(x) / x
        ff = np.where(x > 1e-6, 3.0 * j1 / x, 1.0)
    return ff * np.exp(-0.5 * (q * s_fm) ** 2)


def klein_nystrand_ff(q_mev, A, a_k_fm=0.7):
    """Klein-Nystrand form factor, R_A = 1.23 A^(1/3) fm (COHERENT convention)."""
    q = np.asarray(q_mev, dtype=float) / HBARC_MEV_FM
    r_a = 1.23 * A ** (1.0 / 3.0)
    x = q * r_a
    with np.errstate(invalid="ignore", divide="ignore"):
        j1 = np.sin(x) / x**2 - np.cos(x) / x
        ff = np.where(x > 1e-6, 3.0 * j1 / x, 1.0)
    return ff / (1.0 + (q * a_k_fm) ** 2)


FORM_FACTORS = {"helm": helm_ff, "kn": klein_nystrand_ff}


# ---------------------------------------------------------- cross sections
def weak_charge(N, Z, sin2w=SIN2W):
    return N - (1.0 - 4.0 * sin2w) * Z


def t_max_mev(E_mev, M_mev):
    """Maximum nuclear recoil energy."""
    return 2.0 * E_mev**2 / (M_mev + 2.0 * E_mev)


def e_min_mev(T_mev, M_mev):
    """Minimum neutrino energy able to give recoil T."""
    return 0.5 * (T_mev + np.sqrt(T_mev**2 + 2.0 * M_mev * T_mev))


def dsigma_dT(E_mev, T_mev, A, Z=XE_Z, ff="helm"):
    """SM CEvNS dsigma/dT per nucleus [cm^2/MeV]; zero above T_max.

    E_mev and T_mev broadcast against each other.
    """
    E = np.asarray(E_mev, dtype=float)
    T = np.asarray(T_mev, dtype=float)
    M = A * AMU_MEV
    qw = weak_charge(A - Z, Z)
    q = np.sqrt(2.0 * M * T + T**2)
    F = FORM_FACTORS[ff](q, A)
    kin = 1.0 - M * T / (2.0 * E**2) - T / E
    kin = np.where(T <= t_max_mev(E, M), np.clip(kin, 0.0, None), 0.0)
    pref = GF**2 * M / (4.0 * np.pi) * qw**2 * HBARC_MEV_CM**2
    return pref * F**2 * kin


def sigma_window(E_mev, T_lo_mev, T_hi_mev, A, ff="helm", n_t=400):
    """Cross section per nucleus for recoils in [T_lo, T_hi] [cm^2]."""
    E = np.atleast_1d(np.asarray(E_mev, dtype=float))
    T = np.linspace(T_lo_mev, T_hi_mev, n_t)
    d = dsigma_dT(E[:, None], T[None, :], A, ff=ff)
    return np.trapezoid(d, T, axis=1)


# --------------------------------------------------------------- detector
def n_nuclei(mass_tonnes, molar_mass=XE_MOLAR_MASS):
    return mass_tonnes * 1e6 / molar_mass * N_A


def counts_per_fluence(E_mev, T_lo_kev, T_hi_kev, mass_tonnes, ff="helm",
                       efficiency=1.0, isotopes=XE_ISOTOPES, n_t=400):
    """Expected CEvNS counts in [T_lo, T_hi] per unit fluence (per nu/cm^2)."""
    n_tot = n_nuclei(mass_tonnes)
    k = 0.0
    for A, frac in isotopes:
        k = k + frac * sigma_window(E_mev, T_lo_kev * 1e-3, T_hi_kev * 1e-3, A, ff=ff, n_t=n_t)
    return efficiency * n_tot * k


def poisson_probs(mu):
    """P(exactly one), P(at least one) for Poisson mean mu."""
    mu = np.asarray(mu, dtype=float)
    return mu * np.exp(-mu), -np.expm1(-mu)


# ------------------------------------------------- detector response (LZ)
from scipy.special import ndtr as _ndtr
from scipy.optimize import brentq as _brentq

# LZ nuclear-recoil efficiency, as quoted in the LZ high-energy NR search
# (arXiv:2609.02823): 50% at 5.4 keV and at 269.9 keV, ~96% on average between
# 14 and 250 keV. Approximated here by eps0 * Phi((T-a)/w_lo) * Phi((b-T)/w_hi),
# with a, b solved so that eps = 50% at the two quoted points. The widths w_lo,
# w_hi are NOT from the paper; replace with a digitisation of their Fig. S2 if
# available (lz_nr_efficiency(..., csv="file.csv") with columns T_keV, eff).
LZ_EFF_PLATEAU = 0.96
LZ_EFF_HALF_LO_KEV = 5.4
LZ_EFF_HALF_HI_KEV = 269.9
LZ_EFF_W_LO_KEV = 2.0
LZ_EFF_W_HI_KEV = 10.0


def _lz_eff_shape(T, a, b, eps0, w_lo, w_hi):
    return eps0 * _ndtr((T - a) / w_lo) * _ndtr((b - T) / w_hi)


def _lz_eff_params(eps0=LZ_EFF_PLATEAU, t_lo=LZ_EFF_HALF_LO_KEV, t_hi=LZ_EFF_HALF_HI_KEV,
                   w_lo=LZ_EFF_W_LO_KEV, w_hi=LZ_EFF_W_HI_KEV):
    a, b = t_lo, t_hi
    for _ in range(50):   # the two edges barely talk to each other; iterate to convergence
        a = _brentq(lambda x: _lz_eff_shape(t_lo, x, b, eps0, w_lo, w_hi) - 0.5, t_lo - 10 * w_lo, t_lo + 10 * w_lo)
        b = _brentq(lambda x: _lz_eff_shape(t_hi, a, x, eps0, w_lo, w_hi) - 0.5, t_hi - 10 * w_hi, t_hi + 10 * w_hi)
    return a, b


def lz_nr_efficiency(T_kev, model="lz", flat=1.0, csv=None, **kw):
    """NR selection efficiency vs TRUE recoil energy [keVnr].

    model "lz":   smooth approximation to the LZ curve (see the constants above)
    model "flat": constant `flat`
    model "csv":  linear interpolation of a table (columns T_keV, eff), zero outside it
    """
    T = np.asarray(T_kev, dtype=float)
    if model == "flat":
        return np.full_like(T, float(flat))
    if model == "csv":
        tab = np.genfromtxt(csv, delimiter=",", names=True)
        return np.interp(T, tab["T_keV"], tab["eff"], left=0.0, right=0.0)
    if model == "lz":
        p = dict(eps0=LZ_EFF_PLATEAU, w_lo=LZ_EFF_W_LO_KEV, w_hi=LZ_EFF_W_HI_KEV)
        p.update(kw)
        a, b = _lz_eff_params(**p)
        return _lz_eff_shape(T, a, b, p["eps0"], p["w_lo"], p["w_hi"])
    raise ValueError("model must be 'lz', 'flat' or 'csv'")


def nr_resolution_kev(T_kev, a=1.46, b=0.0):
    """Gaussian width of the reconstructed NR energy [keV]: sqrt(a^2 T + (b T)^2).

    a = 1.46 keV^1/2 gives 23 keV at 248 keV, the statistical uncertainty LZ quotes
    for its event (the parametrisation of Chattaraj et al., arXiv:2609.10504).
    b = 0.093 adds the quoted 23 keV systematic in quadrature (9.3% at 248 keV).
    """
    T = np.asarray(T_kev, dtype=float)
    return np.sqrt(a**2 * np.clip(T, 0, None) + (b * T) ** 2)


def dN_dT_per_fluence(E_mev, T_kev, mass_tonnes, ff="helm", isotopes=XE_ISOTOPES):
    """True-recoil spectrum in natural Xe: counts per keV per (nu/cm^2).

    E_mev (n,) and T_kev (m,) give an (n, m) array.
    """
    E = np.atleast_1d(np.asarray(E_mev, dtype=float))[:, None]
    T = np.atleast_1d(np.asarray(T_kev, dtype=float))[None, :] * 1e-3
    d = sum(frac * dsigma_dT(E, T, A, ff=ff) for A, frac in isotopes)
    return n_nuclei(mass_tonnes) * d * 1e-3


def counts_detected(E_mev, T_lo_kev, T_hi_kev, mass_tonnes, ff="helm", eff=None, n_t=20000):
    """Detected recoils with TRUE energy in [T_lo, T_hi], per unit fluence.

    eff: callable eps(T_keV) or a number (None = 1). Log-spaced T grid.
    """
    T = np.geomspace(T_lo_kev, T_hi_kev, n_t)
    e = 1.0 if eff is None else (eff(T) if callable(eff) else float(eff))
    return np.trapezoid(dN_dT_per_fluence(E_mev, T, mass_tonnes, ff) * e, T, axis=1)


def counts_reco_window(E_mev, R_lo_kev, R_hi_kev, mass_tonnes, ff="helm", eff=None,
                       res_a=1.46, res_b=0.0, n_sigma=6.0, n_t=3000):
    """Detected recoils whose RECONSTRUCTED energy is in [R_lo, R_hi], per unit fluence.

    k = sum_i n_i int dT dsigma_i/dT * eps(T) * P(R_lo < R < R_hi | T),
    with R ~ Gaussian(T, sigma(T)) and sigma(T) from nr_resolution_kev(T, res_a, res_b).
    """
    s_hi = nr_resolution_kev(R_hi_kev, res_a, res_b)
    t_min = max(1e-3, R_lo_kev - n_sigma * s_hi)
    t_max = R_hi_kev + n_sigma * nr_resolution_kev(R_hi_kev + n_sigma * s_hi, res_a, res_b)
    T = np.linspace(t_min, t_max, n_t)
    s = np.maximum(nr_resolution_kev(T, res_a, res_b), 1e-9)
    p_in = _ndtr((R_hi_kev - T) / s) - _ndtr((R_lo_kev - T) / s)
    e = 1.0 if eff is None else (eff(T) if callable(eff) else float(eff))
    return np.trapezoid(dN_dT_per_fluence(E_mev, T, mass_tonnes, ff) * e * p_in, T, axis=1)


def smear_spectrum(T_kev, dndt, R_kev, res_a=1.46, res_b=0.0):
    """Reconstructed-energy spectrum dN/dR from a true spectrum dN/dT on the grid T (last axis)."""
    T = np.asarray(T_kev, dtype=float)
    s = np.maximum(nr_resolution_kev(T, res_a, res_b), 1e-9)
    R = np.asarray(R_kev, dtype=float)
    g = np.exp(-0.5 * ((R[:, None] - T[None, :]) / s[None, :]) ** 2) / (np.sqrt(2 * np.pi) * s[None, :])
    return np.trapezoid(np.asarray(dndt)[..., None, :] * g, T, axis=-1)
