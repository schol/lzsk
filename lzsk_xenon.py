"""LZSK: quasi-elastic (inelastic, from the CEvNS point of view) neutrino interactions in xenon.

At 100 MeV - 1 GeV a neutrino hitting a xenon nucleus mostly scatters off a single
nucleon instead of the whole nucleus:

  * CC, neutrinos      nu_l n -> l- p      on the N = 77.3 neutrons (natural-Xe average)
  * CC, antineutrinos  nubar_l p -> l+ n   on the Z = 54 protons
  * NC quasi-elastic   nu(bar) N -> nu(bar) N   on all 131.3 nucleons
  * nu_tau / nubar_tau: NC only (tau CC threshold ~3.5 GeV)

These deposit tens to hundreds of MeV (a charged lepton and/or a knocked-out nucleon,
plus nuclear de-excitation), far above the WIMP region of interest, so in LZ they would
look nothing like a 248 keV nuclear recoil.

Model: the same free-nucleon cross sections as lzsk_water (Llewellyn Smith CC, Ahrens
et al. NC, dipole form factors, M_A = 1.03 GeV) with a relativistic Fermi gas for the
nucleus: Pauli blocking with Fermi momentum k_F and a binding-energy shift E -> E - E_b.
k_F and E_b for xenon are interpolated in A between the Sn (A=119) and Pb (A=208) values
of Moniz et al., PRL 26, 445 (1971): k_F = 260 / 265 MeV, E_b ~ 42 / 44 MeV, giving
k_F = 261 MeV, E_b = 42 MeV for A = 131.

NOT included, so the numbers are a LOWER BOUND on the interaction rate:
  * single-pion production via the Delta(1232) and higher resonances, which grows from
    zero at ~250 MeV to a sizeable fraction of CCQE by 600-1000 MeV;
  * 2p2h / meson-exchange currents (adds ~10-30% to QE-like rates);
  * low-energy nuclear excitations (giant resonances), important below ~100 MeV;
  * nu-e scattering (negligible).
Coulomb distortion of the outgoing lepton in a Z = 54 nucleus is also neglected.
"""
import numpy as np
import lzsk_water as W

XE_Z = 54
XE_A_AVG = 131.293
XE_N_AVG = XE_A_AVG - XE_Z          # 77.3 neutrons on average in natural Xe
KF_XE_GEV = 0.261                   # Fermi momentum [GeV], Moniz et al. 1971 interpolated
EB_XE_GEV = 0.042                   # binding-energy shift [GeV], same source

SPECIES = W.SPECIES
SPECIES_TEX = W.SPECIES_TEX


def xenon_channels(E_MeV, MA=1.03, kF=KF_XE_GEV, Eb=EB_XE_GEV, anti=False):
    """Quasi-elastic cross sections per Xe nucleus [cm^2], E in MeV.

    Keys: nueCC, numuCC (CC on neutrons for nu, on protons for nubar), NC, NC_p, NC_n.
    """
    E = np.asarray(E_MeV, dtype=float) * 1e-3
    out = {}
    n_target = XE_Z if anti else XE_N_AVG
    for fl in ("e", "mu"):
        out[f"nu{fl}CC"] = n_target * W.sigma_ccqe(E, fl, MA, bound=True, kF=kF, Eb=Eb, anti=anti)
    nc_p = XE_Z * W.sigma_nce(E, "p", MA, bound=True, kF=kF, Eb=Eb, anti=anti)
    nc_n = XE_N_AVG * W.sigma_nce(E, "n", MA, bound=True, kF=kF, Eb=Eb, anti=anti)
    out.update(NC=nc_p + nc_n, NC_p=nc_p, NC_n=nc_n)
    return out


def xenon_species_channels(E_MeV, MA=1.03, kF=KF_XE_GEV, Eb=EB_XE_GEV):
    """Per-Xe-nucleus cross sections for each of the 6 species (whole fluence in that species).

    Returns {species: dict(CC, NC, tot)}; CC = 0 for nu_tau and nubar_tau.
    """
    ch = {False: xenon_channels(E_MeV, MA, kF, Eb, anti=False),
          True: xenon_channels(E_MeV, MA, kF, Eb, anti=True)}
    out = {}
    for sp in SPECIES:
        anti = sp.endswith("bar")
        fl = sp[2:].replace("bar", "")
        c = ch[anti]
        cc = c[f"nu{fl}CC"] if fl in ("e", "mu") else 0.0 * c["NC"]
        out[sp] = dict(CC=cc, NC=c["NC"], tot=cc + c["NC"])
    return out


def xenon_split_sigma(E_MeV, mode="6", MA=1.03, kF=KF_XE_GEV, Eb=EB_XE_GEV):
    """Effective per-Xe-nucleus cross sections for a total fluence split equally among species.

    mode "6": F/6 in each of nu_e, nubar_e, nu_mu, nubar_mu, nu_tau, nubar_tau.
    mode "3nu": F/3 in each of nu_e, nu_mu, nu_tau.
    Keys: eCC, muCC, NC, tot.
    """
    sp = xenon_species_channels(E_MeV, MA, kF, Eb)
    if mode == "6":
        names, f = SPECIES, 1.0 / 6.0
    elif mode == "3nu":
        names, f = ["nue", "numu", "nutau"], 1.0 / 3.0
    else:
        raise ValueError("mode must be '6' or '3nu'")
    out = {"eCC": f * sum(sp[n]["CC"] for n in names if n.startswith("nue")),
           "muCC": f * sum(sp[n]["CC"] for n in names if n.startswith("numu")),
           "NC": f * sum(sp[n]["NC"] for n in names)}
    out["tot"] = out["eCC"] + out["muCC"] + out["NC"]
    return out
