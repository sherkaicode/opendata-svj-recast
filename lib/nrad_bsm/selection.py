"""Event selection of the analysis on reconstructed-level events (numpy port of final_project/signal/common.py:
sr_features and analysis_regions and of scripts/01s_select_skim.py:select_batch, with the options the paper uses:
isolated muons, tight electrons with |eta| < 2.5, electron-muon overlap removal dR < 0.01, the dead-Tile veto of
any selected jet, the N-subjettiness fallback drawn uniformly in the configured range).

Objects (PLB 848 (2024) 138324): signal jets pT > 30 GeV, |eta| < 2.8, JVT below 60 GeV inside |eta| < 2.4;
b-jets DL1dv01 (f_c 0.08, D_b >= 1.42) inside |eta| < 2.5; large-R jets pT > 100 GeV, |eta| < 2.0; veto leptons;
MET with the muons invisible from the jets, electrons and the track soft term."""
from __future__ import annotations

import zlib

import numpy as np

from .jagged import any_within, wrap

CUTS = ["all", "cleaning", "NCB: lead-jet fch", "dead Tile", "trigger", "MET > 250", ">= 2 jets, leading > 250",
        ">= 2 large-R jets", "N_b <= 1", "min dphi < 2", "tau veto"]
TAU_RATIOS = ["tau21_j1", "tau32_j1", "tau21_j2", "tau32_j2"]
DEAD_TILE = {"LBA10": (0.0, 1.0, 10), "EBC21": (-1.7, -0.8, 21), "LBC05": (-1.0, 0.0, 5), "LBA52": (0.0, 1.0, 52)}
DEAD_TILE_PHI_MARGIN = 0.1
MU_ISO_TIGHT = (0.04, 0.15)
NCB_MIN_FCH = 0.02
BATCH = 60_000     # events per batch of the paper's selection (the order of the fallback draws)


def in_dead_tile(eta, phi, phi_margin=DEAD_TILE_PHI_MARGIN):
    width = 2 * np.pi / 64
    out = np.zeros(len(eta), bool)
    for lo, hi, n in DEAD_TILE.values():
        out |= (eta > lo) & (eta < hi) & (np.abs(wrap(phi - (n - 0.5) * width)) < 0.5 * width + phi_margin)
    return out


def features(r, sel):
    """per-event analysis quantities of the smeared events r (smear.Reco); sel: selection config"""
    n = r.n
    jets, ele, mu, taus, lj = r.jets, r.ele, r.mu, r.taus, r.ljets
    # veto leptons: the smeared leptons carry no identification or isolation variables (all pass)
    ept, eeta, ephi = ele["pt"], ele["eta"], ele["phi"]
    ae = np.abs(eeta)
    eok = (ept > 7) & (ae < sel["ele_abs_eta"]) & ~((ae > 1.37) & (ae < 1.52))
    mok = (mu["pt"] > 7) & (np.abs(mu["eta"]) < 2.5)
    if sel.get("emu_or_dr") is not None:
        eok &= ~any_within(eeta, ephi, ele.counts, mu["eta"][mok], mu["phi"][mok], mu.count(mok), sel["emu_or_dr"])
    # overlap removal: jets near a veto electron (dR < 0.2), jets with < 3 tracks near a muon (dR < 0.4), then
    # leptons near a remaining jet with pT > 20 GeV (dR < 0.4)
    j_e = any_within(jets["eta"], jets["phi"], jets.counts, eeta[eok], ephi[eok], ele.count(eok), 0.2)
    j_m = any_within(jets["eta"], jets["phi"], jets.counts, mu["eta"][mok], mu["phi"][mok], mu.count(mok), 0.4)
    J = jets.select(~(j_e | (j_m & (jets["ntrk"] < 3))))
    # float32 as the stored skim layout the paper's selection read (awkward keeps float32 in element-wise
    # operations with Python numbers and sums float32 in float32), so that events at the cut boundaries agree
    pt, eta, phi = J["pt"], J["eta"], J["phi"]
    aeta = np.abs(eta)
    jvt = (J["jvt"] == 1) | (aeta >= 2.4) | (pt >= 60)
    sig = (pt > 30) & (aeta < 2.8) & jvt
    metj = jvt & (((aeta < 2.4) & (pt > 20)) | ((aeta >= 2.4) & (pt > 30)))
    fc, cut = sel["btag_fc"], sel["btag_cut"]
    with np.errstate(divide="ignore", invalid="ignore"):
        db = np.log(J["pb"] / (fc * J["pc"] + (1 - fc) * J["pu"] + 1e-10) + 1e-30)
    isb = sig & (aeta < 2.5) & (db >= cut)
    j20 = pt > 20
    near_e = any_within(eeta, ephi, ele.counts, eta[j20], phi[j20], J.count(j20), 0.4)
    near_m = any_within(mu["eta"], mu["phi"], mu.counts, eta[j20], phi[j20], J.count(j20), 0.4)
    eok &= ~near_e
    mok &= ~near_m
    tok = (taus["pt"] > 20) & (np.abs(taus["eta"]) < 2.5)

    # MET, muons invisible
    mx = -(J.sum32(pt * np.cos(phi), metj) + ele.sum32(ept * np.cos(ephi), eok)) + r.ev["soft_x"]
    my = -(J.sum32(pt * np.sin(phi), metj) + ele.sum32(ept * np.sin(ephi), eok)) + r.ev["soft_y"]
    met, met_phi = np.hypot(mx, my), np.arctan2(my, mx)

    # signal jets, leading first
    S = J.select(sig)
    S.v["trk"] = J["sumpttrk"][sig]
    S = S.sorted_by("pt")
    lead = S.nth("pt", 0, 0.0)
    p1, p2 = S.nth32("pt", 0), S.nth32("pt", 1)
    m2 = 2 * p1 * p2 * (np.cosh(S.nth32("eta", 0) - S.nth32("eta", 1)) - np.cos(S.nth32("phi", 0) - S.nth32("phi", 1)))
    mjj = np.sqrt(np.maximum(np.nan_to_num(m2.astype(np.float64), nan=0.0), 0.0))
    dphi = np.abs(wrap(S["phi"] - np.repeat(met_phi, S.counts)))
    min_dphi = S.min(dphi, 9.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead_fch = S.nth("trk", 0) / np.where(lead > 0, lead, np.nan)
    dead_tile = S.any(in_dead_tile(S["eta"], S["phi"]))

    # large-R jets: the two leading with pT > 100 GeV, |eta| < 2.0
    ls = (lj["pt"] > 100) & (np.abs(lj["eta"]) < 2.0)
    L = lj.select(ls).sorted_by("pt")
    lr = {f"lrj{j + 1}_{k}": L.nth(k, j) for j in (0, 1) for k in ("pt", "eta", "phi", "m")}
    mt = [np.sqrt(lr[f"lrj{j}_m"] ** 2 + lr[f"lrj{j}_pt"] ** 2) for j in (1, 2)]
    mlr2 = (lr["lrj1_m"] ** 2 + lr["lrj2_m"] ** 2
            + 2 * (mt[0] * mt[1] * np.cosh(lr["lrj1_eta"] - lr["lrj2_eta"])
                   - lr["lrj1_pt"] * lr["lrj2_pt"] * np.cos(lr["lrj1_phi"] - lr["lrj2_phi"])))
    lr["mjj_lr"] = np.sqrt(np.maximum(mlr2, 0.0))
    T = {i: (L.nth(f"tau{i}", 0), L.nth(f"tau{i}", 1)) for i in (1, 2, 3)}

    def rat(num, den, j):
        nn, dd = num[j], den[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(dd > 0, nn / np.where(dd > 0, dd, 1.0), np.nan)

    f = {"met": met.astype(np.float64), "met_phi": met_phi.astype(np.float64), "ht": S.sum32(S["pt"]).astype(np.float64),
         "lead_pt": lead, "n_jets": S.counts.copy(),
         "n_b": J.count(isb), "n_lrj": L.counts.copy(), "mjj": mjj, "min_dphi": min_dphi,
         "n_ele": ele.count(eok), "n_mu": mu.count(mok), "n_tau": taus.count(tok),
         "tau21_j1": rat(T[2], T[1], 0), "tau32_j1": rat(T[3], T[2], 0),
         "tau21_j2": rat(T[2], T[1], 1), "tau32_j2": rat(T[3], T[2], 1),
         "lead_fch": lead_fch, "lead_eta": S.nth("eta", 0), "lead_phi": S.nth("phi", 0),
         "dead_tile": dead_tile, **lr,
         "lrj1_tidx": L.nth("tidx", 0, -1).astype(np.int64), "lrj2_tidx": L.nth("tidx", 1, -1).astype(np.int64)}
    # selected muons: two leading (CR2L)
    M = mu.select(mok).sorted_by("pt")
    q1, q2 = M.nth("charge", 0), M.nth("charge", 1)
    f["mu_os"] = np.nan_to_num(q1 * q2, nan=0.0) < 0
    a1, a2 = M.nth32("pt", 0), M.nth32("pt", 1)
    mm2 = 2 * a1 * a2 * (np.cosh(M.nth32("eta", 0) - M.nth32("eta", 1)) - np.cos(M.nth32("phi", 0) - M.nth32("phi", 1)))
    f["m_mumu"] = np.sqrt(np.maximum(np.nan_to_num(mm2.astype(np.float64), nan=0.0), 0.0))
    f["mu1_pt"] = np.nan_to_num(a1.astype(np.float64), nan=0.0)
    return f


def regions(f, sel, cr):
    """masks of the analysis regions (before cleaning and trigger), as common.analysis_regions"""
    base = ((f["met"] > sel["met_trigger"]) & (f["n_jets"] >= 2) & (f["lead_pt"] > sel["lead_jet_pt"])
            & (f["n_lrj"] >= 2) & (f["min_dphi"] < sel["dphi_jet_met"]) & (f["n_tau"] == 0))
    pre = base & (f["n_b"] <= 1)
    zero_l = (f["n_mu"] == 0) & (f["n_ele"] == 0)
    one_mu = (f["n_mu"] == 1) & (f["n_ele"] == 0)
    lo, hi = cr["mumu_window"]
    b1l1b = (f["n_b"] >= cr["cr1l1b_min_b"]) & (f["n_b"] <= cr.get("cr1l1b_max_b", np.inf))
    b2l = f["n_b"] <= cr["cr2l_max_b"]
    two_mu = (f["n_mu"] == 2) & (f["n_ele"] == 0) & f["mu_os"] & (f["m_mumu"] >= lo) & (f["m_mumu"] <= hi)
    vlo, vhi = sel["vr_mj_met"]
    out = {}
    extra = cr.get("extra_kinematic_regions", {})
    for suffix, (mcut, hcut) in [("", (sel["met_sr"], sel["ht_sr"]))] + [(f"_{k}", (v["met"], v["ht"]))
                                                                        for k, v in extra.items()]:
        kin = (f["met"] > mcut) & (f["ht"] > hcut)
        out["SR" + suffix] = pre & kin & zero_l
        out["CR1L" + suffix] = base & kin & one_mu & (f["n_b"] == 0)
        out["CR1L1B" + suffix] = base & kin & one_mu & b1l1b
        out["CR2L" + suffix] = base & kin & two_mu & b2l
        if not suffix:
            out["VRMJ"] = pre & zero_l & (f["met"] > vlo) & (f["met"] <= vhi) & (f["ht"] > sel["ht_sr"])
            out["CR0L"] = pre & zero_l & ~kin
    return out


def select(r, A, name):
    """the selection of the paper on smeared events r: features, weights, region masks and cutflow.
    A: analysis.json; name: model name (seeds the N-subjettiness fallback as the paper's selection)."""
    sel, cr = A["selection"], A["control_regions"]
    f = features(r, sel)
    n = r.n
    w = r.ev["mc_weight"].astype(np.float64) * A["_norm"]          # sigma x L / sum w
    trig = np.full(n, A["trigger_eff"])                              # MET trigger plateau, chain-weighted
    clean = r.ev["n_pv"] >= 1
    ncb_ok = ~((np.abs(f["lead_eta"]) < 2.4) & (f["lead_fch"] < NCB_MIN_FCH))
    tile_ok = ~f["dead_tile"]
    steps = [np.ones(n, bool), clean, ncb_ok, tile_ok, None, f["met"] > sel["met_trigger"],
             (f["n_jets"] >= 2) & (f["lead_pt"] > sel["lead_jet_pt"]), f["n_lrj"] >= 2, f["n_b"] <= 1,
             f["min_dphi"] < sel["dphi_jet_met"], f["n_tau"] == 0]
    cut = {}
    m, wtr = np.ones(n, bool), w.copy()
    for cname, s in zip(CUTS, steps):
        if s is None:
            wtr = w * trig
            m = m & (trig > 0)
        else:
            m = m & s
        ww = wtr[m]
        cut[cname] = [float(ww.sum()), float((ww * ww).sum()), int(m.sum())]
    good = clean & ncb_ok & tile_ok & (trig > 0)
    # N-subjettiness ratio with a non-positive denominator: uniform in the fallback range, drawn per batch of
    # BATCH events and ratio in the order of the paper's selection
    rng = np.random.default_rng([A["selection_seed"], zlib.crc32(name.encode())])
    lo, hi = sel["tau_fallback"]
    fallback = np.zeros(n, bool)
    draws = {k: np.empty(n) for k in TAU_RATIOS}
    for s0 in range(0, n, BATCH):
        nb = min(BATCH, n - s0)
        for k in TAU_RATIOS:
            draws[k][s0:s0 + nb] = rng.uniform(lo, hi, nb)
    for k in TAU_RATIOS:
        bad = ~np.isfinite(f[k])
        fallback |= bad
        f[k] = np.where(bad, draws[k], f[k])
    f["tau_fallback"] = fallback
    f["weight_lumi"] = w * trig
    reg = {k: v & good for k, v in regions(f, sel, cr).items()}
    for k, v in reg.items():
        ww = f["weight_lumi"][v]
        cut[f"region {k}"] = [float(ww.sum()), float((ww * ww).sum()), int(v.sum())]
    # the analysis sample: 0-lepton preselection (CR0L u SR) with the sanity cuts; SR = MET > 600, HT > 600
    oc = A["outlier_cuts"]
    sane = np.ones(n, bool)
    for k, v in oc.items():
        sane &= f[k] < v
    # cutflow continued to the SR of the analysis (package only; the rows above are those of the paper)
    for cname, s in (("lepton veto", (f["n_ele"] == 0) & (f["n_mu"] == 0)),
                     ("MET > 600, HT > 600", (f["met"] > sel["met_sr"]) & (f["ht"] > sel["ht_sr"])),
                     ("sanity cuts", sane)):
        m = m & s
        ww = f["weight_lumi"][m]
        cut[cname] = [float(ww.sum()), float((ww * ww).sum()), int(m.sum())]
    g = A["geometry"]
    corner = (f["met"] > g["met_min"]) & (f["ht"] > g["ht_min"]) & (f["met"] <= g["met_max"])
    zl = reg["SR"] | reg["CR0L"]
    f["in_SR_analysis"] = zl & sane & corner
    f["in_CR_analysis"] = zl & sane & ~((f["met"] > g["met_min"]) & (f["ht"] > g["ht_min"]))
    f["sane"] = sane
    return f, reg, cut
