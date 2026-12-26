"""LZSK: quasi-elastic neutrino and antineutrino interactions in water, 100 MeV - 1 GeV.

Channels, per H2O molecule (2 free protons + 16O with 8 p and 8 n):
  * CC, neutrinos      nu_l n -> l- p      on the 8 bound neutrons of 16O
                       (free H has no neutrons, so no neutrino CC on hydrogen)
  * CC, antineutrinos  nubar_l p -> l+ n   on the 2 free protons (inverse beta decay, IBD)
                       and on the 8 bound protons of 16O
  * NCE  nu(bar) + N -> nu(bar) + N        on the 8 p + 8 n bound in 16O only;
                       NC elastic on the free protons is left out by default
                       (include_nc_H=True adds it back)
  * nu_tau / nubar_tau: NC only (tau CC threshold ~3.5 GeV)

Free-nucleon cross sections: Llewellyn Smith (CC) and Ahrens et al. (NC),
dipole form factors (M_V^2 = 0.71 GeV^2, M_A configurable), G_E^n = 0, induced
pseudoscalar from PCAC. The antineutrino cross sections flip the sign of the
V-A interference (B) term. Free-proton IBD agrees with Strumia & Vissani
(PLB 564, 42 (2003)) to <0.3% for 20 MeV - 1 GeV with the same form factors.

Bound nucleons in 16O: Fermi-gas Pauli blocking factor
    S(|q|) = 3x/4 - x^3/16   (x = |q|/k_F < 2),  S = 1 otherwise,
k_F = 225 MeV, and a binding-energy shift E -> E - E_b (E_b = 27 MeV), the same
for neutrinos and antineutrinos. Fermi motion is not included.

NOT included: resonant/non-resonant pion production (sets in above ~300 MeV;
tens of percent of CCQE by 600 MeV), 2p2h/meson-exchange currents,
nu-e elastic scattering (negligible, <1e-3 of CCQE here), CEvNS on O.
"""
import numpy as np

GF = 1.1663787e-5          # GeV^-2
COS_C = 0.97373
HBARC2 = 0.389379e-27      # GeV^2 cm^2
MP, MN = 0.938272, 0.939565
M_AVG = 0.5 * (MP + MN)
M_LEP = {"e": 0.000511, "mu": 0.105658}
M_PI = 0.13957
SIN2W = 0.2312             # on-shell-ish value appropriate at Q^2 ~ 0.1 GeV^2
GA = 1.2754
MV2 = 0.71
MU_P, MU_N = 2.7928, -1.9130
DELTA_S = 0.0              # strange axial contribution to NC (often -0.1 .. -0.15)
N_A = 6.02214076e23


def _sachs(Q2):
    gd = 1.0 / (1.0 + Q2 / MV2) ** 2
    return dict(GEp=gd, GMp=MU_P * gd, GEn=0.0 * gd, GMn=MU_N * gd)


def _dirac_pauli(GE, GM, tau):
    F1 = (GE + tau * GM) / (1.0 + tau)
    F2 = (GM - GE) / (1.0 + tau)
    return F1, F2


def _abc(Q2, m, F1, F2, FA, FP):
    """Llewellyn Smith A, B, C (F2 normalised to anomalous moment, no xi)."""
    M = M_AVG
    tau = Q2 / (4 * M**2)
    r = m**2 / (4 * M**2)
    A = (m**2 + Q2) / M**2 * (
        (1 + tau) * FA**2 - (1 - tau) * F1**2 + tau * (1 - tau) * F2**2 + 4 * tau * F1 * F2
        - r * ((F1 + F2) ** 2 + (FA + 2 * FP) ** 2 - (Q2 / M**2 + 4) * FP**2)
    )
    B = Q2 / M**2 * FA * (F1 + F2)
    C = 0.25 * (FA**2 + F1**2 + tau * F2**2)
    return A, B, C


def _q2_range(E, m, M1, M2):
    s = M1**2 + 2 * M1 * E
    rs = np.sqrt(s)
    Enu_cm = (s - M1**2) / (2 * rs)
    El_cm = (s + m**2 - M2**2) / (2 * rs)
    pl2 = El_cm**2 - m**2
    ok = (rs >= m + M2) & (pl2 > 0)
    pl = np.sqrt(np.where(ok, pl2, 0.0))
    q2min = -m**2 + 2 * Enu_cm * (El_cm - pl)
    q2max = -m**2 + 2 * Enu_cm * (El_cm + pl)
    return np.where(ok, q2min, np.nan), np.where(ok, q2max, np.nan)


def pauli_factor(Q2, M_target, kF=0.225):
    Q2 = np.clip(Q2, 0.0, None)
    omega = Q2 / (2 * M_target)
    q3 = np.sqrt(Q2 + omega**2)
    x = q3 / kF
    return np.where(x < 2.0, 0.75 * x - x**3 / 16.0, 1.0)


def _integrate(E, m, M1, M2, dsig_fn, bound, kF, n_q=600, pl_min=0.0):
    """Integrate dsigma/dQ2; pl_min > 0 keeps only Q2 where the outgoing lepton momentum exceeds pl_min [GeV]."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    out = np.zeros_like(E)
    for i, e in enumerate(E):
        q2lo, q2hi = _q2_range(e, m, M1, M2)
        if not np.isfinite(q2lo) or q2hi <= q2lo:
            continue
        Q2 = np.linspace(q2lo, q2hi, n_q)
        d = dsig_fn(e, Q2)
        if bound:
            d = d * pauli_factor(Q2, M1, kF)
        if pl_min > 0:
            # energy transfer on a nucleon of mass M1 at rest (binding already in e = E - Eb)
            nu = (Q2 + M2**2 - M1**2) / (2 * M1)
            El = e - nu
            pl = np.sqrt(np.clip(El**2 - m**2, 0.0, None))
            d = d * (pl > pl_min)
        out[i] = np.trapezoid(d, Q2)
    return out * HBARC2


def sigma_ccqe(E_GeV, flavor="mu", MA=1.03, bound=False, kF=0.225, Eb=0.027,
               anti=False, pl_min=0.0):
    """nu_l n -> l- p per neutron, or (anti=True) nubar_l p -> l+ n per proton [cm^2].

    pl_min [GeV]: count only events whose charged lepton has momentum above pl_min.
    """
    m = M_LEP[flavor]
    bsign = -1.0 if anti else 1.0
    M1, M2 = (MP, MN) if anti else (MN, MP)
    E_eff = np.asarray(E_GeV, dtype=float) - (Eb if bound else 0.0)

    def dsig(e, Q2):
        tau = Q2 / (4 * M_AVG**2)
        s = _sachs(Q2)
        F1p, F2p = _dirac_pauli(s["GEp"], s["GMp"], tau)
        F1n, F2n = _dirac_pauli(s["GEn"], s["GMn"], tau)
        F1, F2 = F1p - F1n, F2p - F2n
        FA = GA / (1 + Q2 / MA**2) ** 2
        FP = 2 * M_AVG**2 * FA / (M_PI**2 + Q2)
        A, B, C = _abc(Q2, m, F1, F2, FA, FP)
        su = 4 * M_AVG * e - Q2 - m**2
        pref = M_AVG**2 * GF**2 * COS_C**2 / (8 * np.pi * e**2)
        return np.clip(pref * (A + bsign * B * su / M_AVG**2 + C * su**2 / M_AVG**4), 0, None)

    return _integrate(E_eff, m, M1, M2, dsig, bound, kF, pl_min=pl_min)


def sigma_nce(E_GeV, nucleon="p", MA=1.03, bound=False, kF=0.225, Eb=0.0,
              delta_s=DELTA_S, anti=False):
    """nu N -> nu N (or nubar N -> nubar N if anti) neutral-current elastic, per nucleon [cm^2]."""
    bsign = -1.0 if anti else 1.0
    sign = +1.0 if nucleon == "p" else -1.0
    M = MP if nucleon == "p" else MN
    E_eff = np.asarray(E_GeV, dtype=float) - (Eb if bound else 0.0)

    def dsig(e, Q2):
        tau = Q2 / (4 * M_AVG**2)
        s = _sachs(Q2)
        F1p, F2p = _dirac_pauli(s["GEp"], s["GMp"], tau)
        F1n, F2n = _dirac_pauli(s["GEn"], s["GMn"], tau)
        F1N, F2N = (F1p, F2p) if nucleon == "p" else (F1n, F2n)
        F1 = sign * 0.5 * (F1p - F1n) - 2 * SIN2W * F1N
        F2 = sign * 0.5 * (F2p - F2n) - 2 * SIN2W * F2N
        GD_A = 1.0 / (1 + Q2 / MA**2) ** 2
        FA = sign * 0.5 * GA * GD_A - 0.5 * delta_s * GD_A
        A, B, C = _abc(Q2, 0.0, F1, F2, FA, 0.0)
        su = 4 * M_AVG * e - Q2
        pref = M_AVG**2 * GF**2 / (8 * np.pi * e**2)
        return np.clip(pref * (A + bsign * B * su / M_AVG**2 + C * su**2 / M_AVG**4), 0, None)

    return _integrate(E_eff, 0.0, M, M, dsig, bound, kF)


def water_targets(kilotonnes):
    """Number of H2O molecules."""
    return kilotonnes * 1e9 / 18.0153 * N_A


def water_channels(E_MeV, MA=1.03, kF=0.225, Eb=0.027, anti=False, include_nc_H=False):
    """Cross sections per H2O molecule [cm^2] for each channel, E in MeV.

    Neutrinos: CC on the 8 bound neutrons of 16O (CC_H keys are zero).
    Antineutrinos (anti=True): CC on the 2 free protons (IBD) + 8 bound protons.
    Keys: nueCC, numuCC (totals), nueCC_H, nueCC_O, numuCC_H, numuCC_O (parts),
    NC, NC_H, NC_O. NC = NC_O (16O only) unless include_nc_H=True, in which case the
    free-proton part NC_H is added; NC_H is zero when it is left out.
    The NC is the same for every flavor of nu (or of nubar).
    """
    E = np.asarray(E_MeV, dtype=float) * 1e-3
    out = {}
    for fl in ("e", "mu"):
        if anti:
            cc_H = 2 * sigma_ccqe(E, fl, MA, bound=False, anti=True)
            cc_O = 8 * sigma_ccqe(E, fl, MA, bound=True, kF=kF, Eb=Eb, anti=True)
        else:
            cc_H = 0.0 * E
            cc_O = 8 * sigma_ccqe(E, fl, MA, bound=True, kF=kF, Eb=Eb)
        out[f"nu{fl}CC_H"], out[f"nu{fl}CC_O"], out[f"nu{fl}CC"] = cc_H, cc_O, cc_H + cc_O
    nc_H = 2 * sigma_nce(E, "p", MA, bound=False, anti=anti) if include_nc_H else 0.0 * E
    nc_Op = 8 * sigma_nce(E, "p", MA, bound=True, kF=kF, Eb=Eb, anti=anti)
    nc_On = 8 * sigma_nce(E, "n", MA, bound=True, kF=kF, Eb=Eb, anti=anti)
    out.update(NC=nc_H + nc_Op + nc_On, NC_H=nc_H, NC_O=nc_Op + nc_On)
    return out


SPECIES = ["nue", "nuebar", "numu", "numubar", "nutau", "nutaubar"]
SPECIES_TEX = {"nue": r"$\nu_e$", "nuebar": r"$\bar\nu_e$", "numu": r"$\nu_\mu$",
               "numubar": r"$\bar\nu_\mu$", "nutau": r"$\nu_\tau$", "nutaubar": r"$\bar\nu_\tau$"}


def species_channels(E_MeV, MA=1.03, kF=0.225, Eb=0.027, include_nc_H=False):
    """Per-H2O cross sections [cm^2] for each of the 6 species, whole fluence in that species.

    Returns {species: dict(CC, CC_H, CC_O, NC, NC_H, NC_O, lep)}, lep = "e", "mu" or None.
    For nu_tau and nubar_tau the CC entries are zero.
    """
    ch = {False: water_channels(E_MeV, MA, kF, Eb, anti=False, include_nc_H=include_nc_H),
          True: water_channels(E_MeV, MA, kF, Eb, anti=True, include_nc_H=include_nc_H)}
    out = {}
    for sp in SPECIES:
        anti = sp.endswith("bar")
        fl = sp[2:].replace("bar", "")
        c = ch[anti]
        d = dict(NC=c["NC"], NC_H=c["NC_H"], NC_O=c["NC_O"])
        if fl in ("e", "mu"):
            d.update(CC=c[f"nu{fl}CC"], CC_H=c[f"nu{fl}CC_H"], CC_O=c[f"nu{fl}CC_O"], lep=fl)
        else:
            z = 0.0 * c["NC"]
            d.update(CC=z, CC_H=z, CC_O=z, lep=None)
        out[sp] = d
    return out


def water_split_sigma(E_MeV, mode="6", MA=1.03, kF=0.225, Eb=0.027, include_nc_H=False):
    """Effective cross sections per H2O molecule for a fluence split equally among species.

    mode "6":   F/6 each in nu_e, nubar_e, nu_mu, nubar_mu, nu_tau, nubar_tau (default).
    mode "3nu": F/3 each in nu_e, nu_mu, nu_tau.
    Returns per-molecule sigma_eff such that N = F_total * N_H2O * sigma_eff, with keys
      eCC, muCC            e-like / mu-like CC, all contributions
      eCC_nu, muCC_nu      from neutrinos (on 16O)
      eCC_nubar, muCC_nubar             from antineutrinos (H + 16O)
      eCC_nubar_H, eCC_nubar_O, ...     antineutrino parts: IBD on free H, and 16O
      tauCC (= 0), NC, NC_nu, NC_nubar   (NC on 16O only unless include_nc_H=True)
    """
    sp = species_channels(E_MeV, MA, kF, Eb, include_nc_H)
    if mode == "6":
        names, f = SPECIES, 1.0 / 6.0
    elif mode == "3nu":
        names, f = ["nue", "numu", "nutau"], 1.0 / 3.0
    else:
        raise ValueError("mode must be '6' or '3nu'")
    z = 0.0 * sp["nue"]["NC"]
    out = {}
    for fl in ("e", "mu"):
        nu, nb = f"nu{fl}", f"nu{fl}bar"
        out[f"{fl}CC_nu"] = f * sp[nu]["CC"] if nu in names else z
        for part in ("", "_H", "_O"):
            out[f"{fl}CC_nubar{part}"] = f * sp[nb]["CC" + part] if nb in names else z
        out[f"{fl}CC"] = out[f"{fl}CC_nu"] + out[f"{fl}CC_nubar"]
    out["NC_nu"] = f * sum(sp[n]["NC"] for n in names if not n.endswith("bar"))
    out["NC_nubar"] = f * sum((sp[n]["NC"] for n in names if n.endswith("bar")), z)
    out["NC"] = out["NC_nu"] + out["NC_nubar"]
    out["tauCC"] = z
    return out
