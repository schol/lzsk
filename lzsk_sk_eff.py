"""Approximate Super-K detection efficiencies for the water channels in lzsk_water.py.

These turn interactions into detected events for a burst search in the 22.5 kt fiducial
volume, at the level of "would SK record and reconstruct something". They are deliberately
simple; change the constants below to test other assumptions.

Channel by channel (efficiency per interaction):

e-like CC (nu_e, nubar_e on 16O; nubar_e IBD on free H)
    The electron/positron carries most of E_nu (>~ 80 MeV here), far above the Cherenkov
    threshold and any low-energy trigger: EPS_E_CC (default 0.95) for fiducial/reduction losses.

mu-like CC (nu_mu, nubar_mu)
    Muon with p_mu > P_MU_THR (default 0.200 GeV/c, the p_mu > 200 MeV/c cut of SK's sub-GeV
    mu-like single-ring sample [Super-K I, hep-ex/0501064]; the Cherenkov threshold itself is
    0.120 GeV/c): a mu-like ring, efficiency EPS_MU_RING (0.95). Below the cut the event is
    counted only through its decay electron: SK tags these with 80% (mu-, reduced by
    mu- capture on 16O) and 96% (mu+) efficiency [SK, arXiv:2311.05105]. The fraction of
    events above threshold comes from the same Fermi-gas QE kinematics as the cross section.
    Set P_MU_THR = 0.120 to use the bare Cherenkov threshold instead,
    and USE_MICHEL = False to drop the decay-electron-only events.

NC elastic on 16O
    The knocked-out nucleon is below Cherenkov threshold. The signal is the 16O
    de-excitation gamma (6.18 / 6.32 MeV from 1p3/2 holes, ~87% branching) and secondary
    gammas from nucleon re-interactions; SK's NCQE analysis keeps 54% of these events in a
    7.5-29.5 MeV window after cuts [SK, PRD 99, 032005 (2019)], and T2K's beam-timed NC-gamma
    selection has ~70% signal efficiency. Not every NC event leaves a gamma above threshold,
    so the default EPS_NC = 0.3 is a rough central value, with EPS_NC_RANGE = (0.1, 0.5) as
    a band. Neutron tagging in SK-Gd could raise this; it is not used here.
"""
import numpy as np
import lzsk_water as W

EPS_E_CC = 0.95
EPS_MU_RING = 0.95
P_MU_THR = 0.200          # GeV/c, SK sub-GeV mu-like cut (Cherenkov threshold is 0.120)
USE_MICHEL = True
EPS_MICHEL = {"mu-": 0.80, "mu+": 0.96}
EPS_NC = 0.30
EPS_NC_RANGE = (0.10, 0.50)


def mu_visible_fraction(E_MeV, anti=False, MA=1.03, kF=0.225, Eb=0.027, p_thr=None, part="O"):
    """Fraction of nu_mu (anti=False, 16O) or nubar_mu (anti=True; part "O" or "H") CC QE
    interactions whose muon momentum exceeds p_thr [GeV/c]."""
    p_thr = P_MU_THR if p_thr is None else p_thr
    E = np.asarray(E_MeV, dtype=float) * 1e-3
    bound = part == "O"
    kw = dict(MA=MA, bound=bound, kF=kF, Eb=Eb, anti=anti)
    tot = W.sigma_ccqe(E, "mu", **kw)
    vis = W.sigma_ccqe(E, "mu", pl_min=p_thr, **kw)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, vis / tot, 0.0)


def mu_cc_efficiency(E_MeV, anti=False, part="O", **kw):
    """Detection efficiency for mu-like CC: visible ring, else decay electron only."""
    f = mu_visible_fraction(E_MeV, anti=anti, part=part, **kw)
    mich = EPS_MICHEL["mu+" if anti else "mu-"] if USE_MICHEL else 0.0
    return f * EPS_MU_RING + (1.0 - f) * mich


def species_detected(E_MeV, MA=1.03, kF=0.225, Eb=0.027, eps_nc=None):
    """Like lzsk_water.species_channels, plus detected cross sections and efficiencies.

    Adds to each species: CC_det, NC_det, det (= CC_det + NC_det), int (= CC + NC),
    eff_CC (per CC interaction, H and O combined), eff_NC.
    """
    eps_nc = EPS_NC if eps_nc is None else eps_nc
    sp = W.species_channels(E_MeV, MA=MA, kF=kF, Eb=Eb)
    eff_mu = {False: mu_cc_efficiency(E_MeV, False, "O", MA=MA, kF=kF, Eb=Eb),
              True: mu_cc_efficiency(E_MeV, True, "O", MA=MA, kF=kF, Eb=Eb)}
    eff_mu_H = mu_cc_efficiency(E_MeV, True, "H", MA=MA, kF=kF, Eb=Eb)
    for s, d in sp.items():
        anti = s.endswith("bar")
        if d["lep"] == "e":
            cc_det = EPS_E_CC * d["CC"]
        elif d["lep"] == "mu":
            cc_det = eff_mu[anti] * d["CC_O"] + (eff_mu_H * d["CC_H"] if anti else 0.0)
        else:
            cc_det = 0.0 * d["CC"]
        d["CC_det"] = cc_det
        d["NC_det"] = eps_nc * d["NC"]
        d["det"] = d["CC_det"] + d["NC_det"]
        d["int"] = d["CC"] + d["NC"]
        with np.errstate(invalid="ignore", divide="ignore"):
            d["eff_CC"] = np.where(d["CC"] > 0, cc_det / np.where(d["CC"] > 0, d["CC"], 1), np.nan)
        d["eff_NC"] = eps_nc + 0.0 * d["NC"]
    return sp


def split_detected(E_MeV, mode="6", **kw):
    """Detected cross sections per H2O for a fluence split equally among species
    (mode "6" or "3nu", as lzsk_water.water_split_sigma). Keys eCC, muCC, NC, det, int."""
    sp = species_detected(E_MeV, **kw)
    names, f = (W.SPECIES, 1 / 6) if mode == "6" else (["nue", "numu", "nutau"], 1 / 3)
    out = dict(eCC=0.0, muCC=0.0, NC=0.0, det=0.0, int=0.0)
    for s in names:
        d = sp[s]
        if d["lep"] == "e":
            out["eCC"] = out["eCC"] + f * d["CC_det"]
        elif d["lep"] == "mu":
            out["muCC"] = out["muCC"] + f * d["CC_det"]
        out["NC"] = out["NC"] + f * d["NC_det"]
        out["det"] = out["det"] + f * d["det"]
        out["int"] = out["int"] + f * d["int"]
    return out
