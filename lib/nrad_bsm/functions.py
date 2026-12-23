# Copied unchanged (below this header) from final_project/signal/functions.py, the smearing functions of the
# analysis note (Appendix D). Only FunctionResponse is used by the package; the derive* functions built
# data/functions.json from the lookup pools and are kept for reference.
"""Smearing functions: a parametric detector response derived from the Open Data simulation.

The lookup of common.Response copies, for each truth object, the reconstruction of one of its 20 most similar
simulated truth objects. This module summarizes the same matched truth/reconstructed pairs (response.npz, the
even-eventNumber half of the truth-matching skim) by functions, as fast simulations do (Rivet smearing functions,
Delphes cards), and draws the response from them:

  small-R jets, per truth flavour (light, c, b, tau)
      efficiency, pT scale (median reco/truth pT)        tables in (|eta|, pT); the scale linear in log pT
      pT resolution                                       sigma/pT = N/pT (+) S/sqrt(pT) (+) C per |eta| bin, fitted
                                                          to the 68% half-width of reco/truth pT; Gaussian,
                                                          truncated at the lowest reconstructed pT stored in the
                                                          catalogue (the efficiency already counts that loss)
      eta, phi and mass shifts                            Gaussian, tabulated in (|eta|, pT)
      JVT, b-tagging (DL1dv01 at the analysis working point), tau identification
                                                          pass probabilities in (|eta|, pT)
      charged-track fraction, number of tracks           inverse cumulative distributions (21 quantiles)
  large-R jets
      efficiency, pT scale and resolution                 as for small-R jets (|eta| bins 0-1, 1-2, 2-3)
      mass shift (reco - truth)/pT                        Gaussian in (pT, m/pT)
      tau21, tau32                                        mean and width: cubic polynomials of log pT, truth tau21,
                                                          tau32 and m/pT (+ linear |eta|); the standardized
                                                          residuals of both are drawn together from their 2D
                                                          histogram (keeps their shape and correlation)
  MET track soft term                                     Gaussian along and across the truth soft momentum,
                                                          tabulated in truth HT and soft-momentum magnitude
  pile-up jets                                            histograms (jets per event per mu bin, (pT, |eta|), mu and
                                                          vertices) and pass probabilities; a library of pile-up
                                                          events is drawn from them once, with a fixed seed
Leptons are unchanged (flat efficiencies of the smearing configuration). Attributes the selection does not use
(EMFrac, timing, fJVT, D2, C2, ECF, Split12) are set to their median.

FunctionResponse has the interface of common.Response (meta, pools, draw, pile-up arrays), so common.smear and
the drivers that use it (closure.py, smear.py, through closure_functions.py and smear_functions.py) run unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

UNDEF = -1.0
QS = np.linspace(0.0, 1.0, 21)
MIN_N = 30            # matched objects for a bin to define its own values; fewer: copied from the nearest bin
SR_PT = np.array([10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 170, 220, 300, 400, 550, 750, 1000, 1400, 2000,
                  2800, 8000.0])
SR_ETA = np.array([0.0, 0.8, 1.5, 2.1, 2.5, 2.8, 3.2, 4.0, 5.01])
LR_PT = np.array([50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1300, 1700, 2200, 3000, 8000.0])
LR_ETA = np.array([0.0, 1.0, 2.0, 3.01])
LR_MOPT = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45, 5.0])
LR_UNDEF_PT = np.array([50, 200, 500, 1000, 8000.0])
SOFT_HT = np.array([0, 100, 200, 400, 800, 1500, 1e9])
SOFT_T = np.array([0, 10, 20, 40, 80, 1e9])
PU_MU = np.array([0, 15, 20, 25, 30, 35, 40, 100.0])
PU_PT = np.array([15, 20, 30, 40, 60, 100, 200, 2000.0])
PU_ETA = np.array([0.0, 1.2, 2.4, 2.8, 3.2, 5.0])
EPS_EDGES = np.linspace(-6.0, 6.0, 61)
BTAG = (0.08, 1.42)                     # DL1dv01 f_c and cut of the analysis
TAG, NOTAG = (0.01, 0.01, 0.98), (0.98, 0.01, 0.01)   # (pu, pc, pb) written for tagged / untagged jets
CLASS_NAMES = ["light", "c", "b", "tau"]


# ----------------------------------------------------------------------------- helpers
def _bin(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def _groups(idx, nbins):
    o = np.argsort(idx, kind="stable")
    s = idx[o]
    a = np.searchsorted(s, np.arange(nbins), side="left")
    b = np.searchsorted(s, np.arange(nbins), side="right")
    return [o[i:j] for i, j in zip(a, b)]


def _hw(x):
    """median and 68% half-width"""
    q16, q50, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    return float(q50), float(0.5 * (q84 - q16))


def _fill(tab, ok):
    """copy every bin without enough entries (ok False) from the nearest valid bin of its row (last axis), or
    from the nearest valid row; tab has shape (rows, cols, ...)"""
    tab = tab.copy()
    rows, cols = ok.shape
    for i in range(rows):
        good = np.flatnonzero(ok[i])
        if len(good) == 0:
            continue
        for j in np.flatnonzero(~ok[i]):
            tab[i, j] = tab[i, good[np.argmin(np.abs(good - j))]]
    rok = ok.any(axis=1)
    good_rows = np.flatnonzero(rok)
    for i in np.flatnonzero(~rok):
        tab[i] = tab[good_rows[np.argmin(np.abs(good_rows - i))]]
    return tab


def _reco_floor(reco_pt):
    """lowest reconstructed pT stored in the catalogue (the jet containers keep jets above a threshold); the
    measured efficiency already counts the jets lost there, so the response is drawn above it"""
    return float(np.quantile(reco_pt, 1e-4)) if len(reco_pt) else 0.0


def _draw_r(jes, sig, pt, floor, rng):
    """reconstructed/truth pT: Gaussian of mean jes and relative width sig, truncated at the storage threshold
    (r pT >= floor), so that the fraction of kept jets is the measured efficiency"""
    from scipy.special import ndtr, ndtri
    s = np.maximum(jes * sig, 1e-6)
    lo = ndtr((floor / pt - jes) / s)
    u = lo + (1.0 - lo) * rng.random(len(pt))
    return np.maximum(jes + s * ndtri(np.clip(u, 1e-15, 1.0 - 1e-15)), 0.05)


def nsc(pt, n, s, c):
    pt = np.asarray(pt, float)
    return np.sqrt((n / pt) ** 2 + s ** 2 / pt + c ** 2)


def _fit_nsc(x, y, w):
    from scipy.optimize import curve_fit
    try:
        p, _ = curve_fit(nsc, x, y, p0=(3.0, 0.8, 0.03), sigma=1.0 / w, bounds=(0, [60.0, 5.0, 0.5]), maxfev=20000)
        return [float(v) for v in p]
    except Exception:          # noqa: BLE001 - a failed fit falls back to the table
        return None


def _qdraw(q, u):
    """values at probabilities u from per-row quantile tables q (n, len(QS))"""
    pos = u * (len(QS) - 1)
    i = np.minimum(pos.astype(int), len(QS) - 2)
    f = pos - i
    r = np.arange(len(u))
    return q[r, i] + f * (q[r, i + 1] - q[r, i])


def _poly(u):
    """monomials up to degree 3 of the columns of u (n, 4): 35 columns"""
    cols = [np.ones(len(u))]
    for i in range(4):
        cols.append(u[:, i])
    for i in range(4):
        for j in range(i, 4):
            cols.append(u[:, i] * u[:, j])
    for i in range(4):
        for j in range(i, 4):
            for k in range(j, 4):
                cols.append(u[:, i] * u[:, j] * u[:, k])
    return np.column_stack(cols)


def _tau_design(pt, aeta, t21, t32, mopt):
    u = np.column_stack([np.log(np.clip(pt, 80.0, 4000.0)) - 6.5, t21 - 0.5, t32 - 0.65,
                         (np.clip(mopt, 0.0, 0.6) - 0.1) * 5.0])
    return np.column_stack([_poly(u), np.clip(aeta, 0.0, 2.5)])


def _hist2d_draw(h, ex, ey, n, rng):
    p = h.ravel() / h.sum()
    k = rng.choice(len(p), size=n, p=p)
    i, j = np.divmod(k, h.shape[1])
    return (ex[i] + rng.random(n) * (ex[i + 1] - ex[i]), ey[j] + rng.random(n) * (ey[j + 1] - ey[j]))


def _tagscores(passed):
    out = np.empty((len(passed), 3))
    out[passed] = TAG
    out[~passed] = NOTAG
    return out


def _db(pu, pc, pb):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(pb / (BTAG[0] * pc + (1 - BTAG[0]) * pu + 1e-10) + 1e-30)


# ----------------------------------------------------------------------------- derivation
def _derive_small(X, Y, cols, scale):
    pt = np.exp(X[:, 0] * scale["log_pt"])
    ae = X[:, 1] * scale["abs_eta"]
    col = {c: Y[:, i] for i, c in enumerate(cols)}
    m = col["matched"] > 0.5
    ne, npt = len(SR_ETA) - 1, len(SR_PT) - 1
    G = _groups(_bin(ae, SR_ETA) * npt + _bin(pt, SR_PT), ne * npt)
    shp = (ne, npt)
    T = {k: np.zeros(shp) for k in ("n", "nm", "eff", "jes", "hw", "deta_w", "dphi_w", "dm_mean", "dm_w", "jvt",
                                     "btag", "taufake", "pt_mean")}
    T["fch_q"] = np.zeros(shp + (len(QS),))
    T["ntrk_q"] = np.zeros(shp + (len(QS),))
    D = _db(col["btag_DL1dv01_pu"], col["btag_DL1dv01_pc"], col["btag_DL1dv01_pb"])
    for g, idx in enumerate(G):
        a, b = divmod(g, npt)
        T["n"][a, b] = len(idx)
        if len(idx) == 0:
            continue
        T["eff"][a, b] = m[idx].mean()
        im = idx[m[idx]]
        T["nm"][a, b] = len(im)
        if len(im) < MIN_N:
            continue
        T["pt_mean"][a, b] = pt[im].mean()
        T["jes"][a, b], w = _hw(col["r_pt"][im])
        T["hw"][a, b] = w / T["jes"][a, b]
        T["deta_w"][a, b] = _hw(col["deta"][im])[1]
        T["dphi_w"][a, b] = _hw(col["dphi"][im])[1]
        T["dm_mean"][a, b], T["dm_w"][a, b] = _hw(col["dmpt"][im])
        T["jvt"][a, b] = np.mean(col["jet_NNJvtPass"][im] > 0.5)
        T["btag"][a, b] = np.mean(D[im] >= BTAG[1])
        T["taufake"][a, b] = np.mean(col["tau_fake"][im] > 0.5)
        reco_pt = col["r_pt"][im] * pt[im]
        T["fch_q"][a, b] = np.quantile(col["jet_SumPtTrkPt500"][im] / np.maximum(reco_pt, 1e-3), QS)
        T["ntrk_q"][a, b] = np.quantile(col["jet_NumTrkPt500"][im], QS)
    ok_m, ok_n = T["nm"] >= MIN_N, T["n"] >= MIN_N
    sparse = not ok_m.any()
    if sparse:
        # too few jets of this class for any bin (tau jets without ttbar): every bin takes the class-wide values
        im = np.flatnonzero(m)
        T["eff"][:] = m.mean()
        T["pt_mean"][:] = pt[im].mean()
        T["jes"][:], w = _hw(col["r_pt"][im])
        T["hw"][:] = w / T["jes"][0, 0]
        T["deta_w"][:] = _hw(col["deta"][im])[1]
        T["dphi_w"][:] = _hw(col["dphi"][im])[1]
        T["dm_mean"][:], T["dm_w"][:] = _hw(col["dmpt"][im])
        T["jvt"][:] = np.mean(col["jet_NNJvtPass"][im] > 0.5)
        T["btag"][:] = np.mean(D[im] >= BTAG[1])
        T["taufake"][:] = np.mean(col["tau_fake"][im] > 0.5)
        T["fch_q"][:] = np.quantile(col["jet_SumPtTrkPt500"][im] / np.maximum(col["r_pt"][im] * pt[im], 1e-3), QS)
        T["ntrk_q"][:] = np.quantile(col["jet_NumTrkPt500"][im], QS)
    else:
        for k in T:
            if k in ("n", "nm"):
                continue
            T[k] = _fill(T[k], ok_n if k == "eff" else ok_m)
    fits = []
    for a in range(ne):
        s = (T["nm"][a] >= 200) & (SR_PT[:-1] >= 20)
        fits.append(_fit_nsc(T["pt_mean"][a][s], T["hw"][a][s], np.sqrt(2 * T["nm"][a][s]) / T["hw"][a][s])
                    if s.sum() >= 4 else None)
    mm = m
    const = {c: float(np.median(col[c][mm])) for c in ("jet_DFCommonJets_fJvt", "jet_EMFrac", "jet_Timing")}
    out = {k: v.tolist() for k, v in T.items()}
    out.update(jer_fit=fits, const=const, sparse=sparse, reco_floor=_reco_floor(col["r_pt"][m] * pt[m]))
    return out


def _derive_large(X, Y, cols, scale, rng):
    pt = np.exp(X[:, 0] * scale["log_pt"])
    ae = X[:, 1] * scale["abs_eta"]
    t21, t32 = X[:, 2] * scale["tau21"], X[:, 3] * scale["tau32"]
    mopt = X[:, 4] * scale["m_over_pt"]
    col = {c: Y[:, i] for i, c in enumerate(cols)}
    m = col["matched"] > 0.5
    ne, npt, nmo = len(LR_ETA) - 1, len(LR_PT) - 1, len(LR_MOPT) - 1
    G = _groups(_bin(ae, LR_ETA) * npt + _bin(pt, LR_PT), ne * npt)
    T = {k: np.zeros((ne, npt)) for k in ("n", "nm", "eff", "jes", "hw", "deta_w", "dphi_w", "pt_mean")}
    for g, idx in enumerate(G):
        a, b = divmod(g, npt)
        T["n"][a, b] = len(idx)
        if len(idx) == 0:
            continue
        T["eff"][a, b] = m[idx].mean()
        im = idx[m[idx]]
        T["nm"][a, b] = len(im)
        if len(im) < MIN_N:
            continue
        T["pt_mean"][a, b] = pt[im].mean()
        T["jes"][a, b], w = _hw(col["r_pt"][im])
        T["hw"][a, b] = w / T["jes"][a, b]
        T["deta_w"][a, b] = _hw(col["deta"][im])[1]
        T["dphi_w"][a, b] = _hw(col["dphi"][im])[1]
    for k in T:
        if k not in ("n", "nm"):
            T[k] = _fill(T[k], (T["n"] if k == "eff" else T["nm"]) >= MIN_N)
    fits = []
    for a in range(ne):
        s = (T["nm"][a] >= 200) & (LR_PT[:-1] >= 100)
        fits.append(_fit_nsc(T["pt_mean"][a][s], T["hw"][a][s], np.sqrt(2 * T["nm"][a][s]) / T["hw"][a][s])
                    if s.sum() >= 4 else None)
    # mass shift in (pT, m/pT)
    Gm = _groups(_bin(pt[m], LR_PT) * nmo + _bin(mopt[m], LR_MOPT), npt * nmo)
    M = {k: np.zeros((npt, nmo)) for k in ("nm", "dm_mean", "dm_w")}
    dm = col["dmpt"][m]
    for g, idx in enumerate(Gm):
        a, b = divmod(g, nmo)
        M["nm"][a, b] = len(idx)
        if len(idx) >= MIN_N:
            M["dm_mean"][a, b], M["dm_w"][a, b] = _hw(dm[idx])
    for k in ("dm_mean", "dm_w"):
        M[k] = _fill(M[k], M["nm"] >= MIN_N)
    # tau21, tau32 for truth-defined ratios: polynomial mean and width, 2D residual histogram
    r21, r32 = col["t21_r"], col["t32_r"]
    tdef = m & (t21 >= 0) & (t32 >= 0) & (pt >= 80)
    both = tdef & (r21 >= 0) & (r32 >= 0)
    idx = np.flatnonzero(both)
    if len(idx) > 600000:
        idx = rng.choice(idx, 600000, replace=False)
    A = _tau_design(pt[idx], ae[idx], t21[idx], t32[idx], mopt[idx])
    tau = {}
    eps = []
    for name, r in (("t21", r21), ("t32", r32)):
        cm, *_ = np.linalg.lstsq(A, r[idx], rcond=None)
        res = r[idx] - A @ cm
        cw, *_ = np.linalg.lstsq(A, np.abs(res), rcond=None)
        sig = np.clip(np.sqrt(np.pi / 2) * (A @ cw), 0.01, 0.5)
        eps.append(np.clip(res / sig, -5.999, 5.999))
        tau[f"{name}_mean"] = cm.tolist()
        tau[f"{name}_width"] = cw.tolist()
    h, _, _ = np.histogram2d(eps[0], eps[1], [EPS_EDGES, EPS_EDGES])
    tau["eps_hist"] = h.tolist()
    # reconstructed ratio undefined although the truth one is defined: probability per pT bin
    ib = _bin(pt, LR_PT)
    for name, r in (("t21", r21), ("t32", r32)):
        p = np.zeros(npt)
        for b in range(npt):
            s = tdef & (ib == b)
            p[b] = np.mean(r[s] < 0) if s.sum() >= MIN_N else np.nan
        good = np.flatnonzero(np.isfinite(p))
        for j in np.flatnonzero(~np.isfinite(p)):
            p[j] = p[good[np.argmin(np.abs(good - j))]]
        tau[f"{name}_p_undef"] = p.tolist()
    # truth ratio undefined: the reconstructed pairs of such jets (empirical, per coarse pT bin)
    und = m & ((t21 < 0) | (t32 < 0))
    iu = _bin(pt, LR_UNDEF_PT)
    pairs = []
    for b in range(len(LR_UNDEF_PT) - 1):
        k = np.flatnonzero(und & (iu == b))
        if len(k) > 2000:
            k = rng.choice(k, 2000, replace=False)
        pairs.append(np.column_stack([r21[k], r32[k]]).round(4).tolist())
    tau["undef_pairs"] = pairs
    const = {c: float(np.median(col[c][m])) for c in ("D2", "C2", "ECF1n", "ECF2n", "ECF3n", "Split12n")}
    out = {k: v.tolist() for k, v in T.items()}
    out.update(reco_floor=_reco_floor(col["r_pt"][m] * pt[m]))
    out.update(jer_fit=fits, mass={k: v.tolist() for k, v in M.items()}, tau=tau, const=const,
               frac_truth_undefined=float(und.sum() / max(m.sum(), 1)))
    return out


def _derive_soft(X, Y, scale):
    tmag = np.expm1(X[:, 0] * scale["log_t"])
    ht = np.expm1(X[:, 1] * scale["log_ht"])
    nh, nt = len(SOFT_HT) - 1, len(SOFT_T) - 1
    G = _groups(_bin(ht, SOFT_HT) * nt + _bin(tmag, SOFT_T), nh * nt)
    S = {k: np.zeros((nh, nt)) for k in ("n", "par_mean", "par_w", "perp_mean", "perp_w")}
    for g, idx in enumerate(G):
        a, b = divmod(g, nt)
        S["n"][a, b] = len(idx)
        if len(idx) >= MIN_N:
            S["par_mean"][a, b], S["par_w"][a, b] = _hw(Y[idx, 0])
            S["perp_mean"][a, b], S["perp_w"][a, b] = _hw(Y[idx, 1])
    for k in S:
        if k != "n":
            S[k] = _fill(S[k], S["n"] >= MIN_N)
    return {k: v.tolist() for k, v in S.items()}


def _derive_pileup(P, off, ev, cols):
    col = {c: P[:, i] for i, c in enumerate(cols)}
    nj = np.diff(off)
    mu = ev[:, 0]
    out = {}
    h, _, _ = np.histogram2d(mu, ev[:, 2], [np.arange(0, 101, 1.0), np.arange(0.5, 101.5, 1.0)])
    out["mu_npv_hist"] = h.tolist()
    imu = _bin(mu, PU_MU)
    out["njet_hist"] = [np.bincount(nj[imu == b], minlength=61)[:61].tolist() for b in range(len(PU_MU) - 1)]
    pt, ae = col["pt"], np.abs(col["eta"])
    out["pt_edges"] = np.geomspace(15, 2000, 41).tolist()
    out["eta_edges"] = np.linspace(0, 5.0, 51).tolist()
    h, _, _ = np.histogram2d(np.clip(pt, 15, 1999), np.clip(ae, 0, 4.999), [out["pt_edges"], out["eta_edges"]])
    out["pt_eta_hist"] = h.tolist()
    ip, ie = _bin(pt, PU_PT), _bin(ae, PU_ETA)
    jvt = np.zeros((len(PU_ETA) - 1, len(PU_PT) - 1))
    n = np.zeros_like(jvt)
    for a in range(jvt.shape[0]):
        for b in range(jvt.shape[1]):
            s = (ie == a) & (ip == b)
            n[a, b] = s.sum()
            jvt[a, b] = np.mean(col["jet_NNJvtPass"][s] > 0.5) if s.sum() else 0.0
    out["jvt"] = _fill(jvt, n >= MIN_N).tolist()
    D = _db(col["btag_DL1dv01_pu"], col["btag_DL1dv01_pc"], col["btag_DL1dv01_pb"])
    out["btag"] = float(np.mean(D[ae < 2.5] >= BTAG[1]))
    out["taufake"] = float(np.mean(col["tau_fake"] > 0.5))
    out["fch_q"] = np.quantile(col["jet_SumPtTrkPt500"] / np.maximum(pt, 1e-3), QS).tolist()
    out["ntrk_q"] = np.quantile(col["jet_NumTrkPt500"], QS).tolist()
    out["mopt_q"] = np.quantile(col["m"] / np.maximum(pt, 1e-3), QS).tolist()
    out["const"] = {c: float(np.median(col[c])) for c in ("jet_DFCommonJets_fJvt", "jet_EMFrac", "jet_Timing")}
    out["mean_jets_per_event"] = float(nj.mean())
    return out


def derive(response_path, seed=5):
    """parameters of the smearing functions from a response file of build_response.py (JSON-serializable)"""
    rng = np.random.default_rng(seed)
    z = np.load(response_path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    small = []
    for c in range(4):
        print(f"  small-R {CLASS_NAMES[c]}", flush=True)
        small.append(_derive_small(z[f"sr_X_{c}"], z[f"sr_Y_{c}"], meta["sr_cols"], meta["small_r_scale"]))
    print("  large-R", flush=True)
    large = _derive_large(z["lr_X"], z["lr_Y"], meta["lr_cols"], meta["large_r_scale"], rng)
    print("  soft term, pile-up", flush=True)
    soft = _derive_soft(z["soft_X"], z["soft_Y"], meta["soft_scale"])
    pu = _derive_pileup(z["pu_jets"], z["pu_offsets"], z["pu_event"], meta["pu_cols"])
    keep = ("sr_cols", "lr_cols", "pu_cols", "soft_cols", "pu_event_cols", "small_r_scale", "large_r_scale",
            "soft_scale", "derive_parity", "files", "excluded_groups", "dsids")
    meta_out = {k: meta[k] for k in keep if k in meta}
    meta_out.update(kind="functions", source=str(response_path))
    edges = {"SR_PT": SR_PT, "SR_ETA": SR_ETA, "LR_PT": LR_PT, "LR_ETA": LR_ETA, "LR_MOPT": LR_MOPT,
             "LR_UNDEF_PT": LR_UNDEF_PT, "SOFT_HT": SOFT_HT, "SOFT_T": SOFT_T, "PU_MU": PU_MU, "PU_PT": PU_PT,
             "PU_ETA": PU_ETA, "EPS_EDGES": EPS_EDGES, "QS": QS}
    return {"meta": meta_out, "edges": {k: v.tolist() for k, v in edges.items()}, "small": small, "large": large,
            "soft": soft, "pileup": pu}


# ----------------------------------------------------------------------------- application
class FunctionResponse:
    """the smearing functions with the interface of common.Response"""

    N_PILEUP_EVENTS = 300000

    def __init__(self, path, seed=20261220):
        p = json.loads(Path(path).read_text())
        self.p = p
        self.meta = p["meta"]
        self.sr = {c: ("sr", c) for c in range(4)}
        self.lr = ("lr", 0)
        self.soft = ("soft", 0)
        self.sr_cols, self.lr_cols, self.pu_cols = self.meta["sr_cols"], self.meta["lr_cols"], self.meta["pu_cols"]
        self.E = {k: np.asarray(v) for k, v in p["edges"].items()}
        self.small = [{k: (np.asarray(v) if isinstance(v, list) and k != "jer_fit" else v) for k, v in t.items()}
                      for t in p["small"]]
        L = p["large"]
        self.large = {k: (np.asarray(v) if isinstance(v, list) and k != "jer_fit" else v) for k, v in L.items()
                      if k not in ("mass", "tau")}
        self.mass = {k: np.asarray(v) for k, v in L["mass"].items()}
        t = L["tau"]
        self.tau = {k: np.asarray(t[k]) for k in ("t21_mean", "t21_width", "t32_mean", "t32_width", "eps_hist",
                                                    "t21_p_undef", "t32_p_undef")}
        self.tau_pairs = [np.asarray(x).reshape(-1, 2) for x in t["undef_pairs"]]
        self.softp = {k: np.asarray(v) for k, v in p["soft"].items()}
        self._build_pileup(np.random.default_rng(seed))

    # ---- small-R jets
    def _jes_sig(self, T, pt, ie, edges_pt):
        jes = np.empty(len(pt))
        sig = np.empty(len(pt))
        lc = np.log(np.sqrt(edges_pt[:-1] * edges_pt[1:]))     # bin centres in log pT (strictly increasing)
        for a in np.unique(ie):
            s = ie == a
            jes[s] = np.interp(np.log(pt[s]), lc, T["jes"][a])
            fit = T["jer_fit"][a]
            if fit is not None:
                sig[s] = nsc(np.clip(pt[s], 15.0, 8000.0), *fit)
            else:
                sig[s] = T["hw"][a][_bin(pt[s], edges_pt)]
        return jes, sig

    def _small(self, c, X, rng):
        sc = self.meta["small_r_scale"]
        T = self.small[c]
        n = len(X)
        pt = np.exp(X[:, 0] * sc["log_pt"])
        ae = X[:, 1] * sc["abs_eta"]
        ie, ip = _bin(ae, self.E["SR_ETA"]), _bin(pt, self.E["SR_PT"])
        jes, sig = self._jes_sig(T, pt, ie, self.E["SR_PT"])
        r = _draw_r(jes, sig, pt, T.get("reco_floor", 0.0), rng)
        v = {"matched": (rng.random(n) < T["eff"][ie, ip]).astype(float), "r_pt": r,
             "deta": T["deta_w"][ie, ip] * rng.standard_normal(n), "dphi": T["dphi_w"][ie, ip] * rng.standard_normal(n),
             "dmpt": T["dm_mean"][ie, ip] + T["dm_w"][ie, ip] * rng.standard_normal(n),
             "jet_NNJvtPass": (rng.random(n) < T["jvt"][ie, ip]).astype(float),
             "jet_NumTrkPt500": np.round(_qdraw(T["ntrk_q"][ie, ip], rng.random(n))),
             "jet_SumPtTrkPt500": np.maximum(_qdraw(T["fch_q"][ie, ip], rng.random(n)), 0.0) * r * pt,
             "tau_fake": (rng.random(n) < T["taufake"][ie, ip]).astype(float)}
        v.update(T["const"])
        tag = _tagscores(rng.random(n) < T["btag"][ie, ip])
        for i, x in enumerate(("pu", "pc", "pb")):
            v[f"btag_DL1dv01_{x}"] = tag[:, i]
            v[f"btag_GN2v00_{x}"] = tag[:, i]
        return np.column_stack([np.broadcast_to(np.asarray(v[k], float), (n,)) for k in self.sr_cols])

    # ---- large-R jets
    def _large(self, X, rng):
        sc = self.meta["large_r_scale"]
        L = self.large
        n = len(X)
        pt = np.exp(X[:, 0] * sc["log_pt"])
        ae = X[:, 1] * sc["abs_eta"]
        t21, t32 = X[:, 2] * sc["tau21"], X[:, 3] * sc["tau32"]
        mopt = X[:, 4] * sc["m_over_pt"]
        ie, ip = _bin(ae, self.E["LR_ETA"]), _bin(pt, self.E["LR_PT"])
        jes, sig = self._jes_sig(L, pt, ie, self.E["LR_PT"])
        r = _draw_r(jes, sig, pt, L.get("reco_floor", 0.0), rng)
        im = _bin(mopt, self.E["LR_MOPT"])
        v = {"matched": (rng.random(n) < L["eff"][ie, ip]).astype(float), "r_pt": r,
             "deta": L["deta_w"][ie, ip] * rng.standard_normal(n), "dphi": L["dphi_w"][ie, ip] * rng.standard_normal(n),
             "dmpt": self.mass["dm_mean"][ip, im] + self.mass["dm_w"][ip, im] * rng.standard_normal(n),
             "t21_t": np.where(t21 >= 0, t21, UNDEF), "t32_t": np.where(t32 >= 0, t32, UNDEF)}
        r21, r32 = np.full(n, UNDEF), np.full(n, UNDEF)
        d = (t21 >= 0) & (t32 >= 0)
        if d.any():
            A = _tau_design(pt[d], ae[d], t21[d], t32[d], mopt[d])
            e21, e32 = _hist2d_draw(self.tau["eps_hist"], self.E["EPS_EDGES"], self.E["EPS_EDGES"], int(d.sum()), rng)
            s21 = np.clip(np.sqrt(np.pi / 2) * (A @ self.tau["t21_width"]), 0.01, 0.5)
            s32 = np.clip(np.sqrt(np.pi / 2) * (A @ self.tau["t32_width"]), 0.01, 0.5)
            x21 = np.clip(A @ self.tau["t21_mean"] + s21 * e21, 0.0, 1.0)
            x32 = np.clip(A @ self.tau["t32_mean"] + s32 * e32, 0.0, 1.0)
            ipd = ip[d]
            x21 = np.where(rng.random(len(x21)) < self.tau["t21_p_undef"][ipd], UNDEF, x21)
            x32 = np.where(rng.random(len(x32)) < self.tau["t32_p_undef"][ipd], UNDEF, x32)
            r21[d], r32[d] = x21, x32
        u = ~d
        if u.any():
            iu = _bin(pt[u], self.E["LR_UNDEF_PT"])
            p21, p32 = np.full(int(u.sum()), UNDEF), np.full(int(u.sum()), UNDEF)
            for b in np.unique(iu):
                pairs = self.tau_pairs[b] if len(self.tau_pairs[b]) else next(x for x in self.tau_pairs if len(x))
                s = iu == b
                k = rng.integers(0, len(pairs), int(s.sum()))
                p21[s], p32[s] = pairs[k, 0], pairs[k, 1]
            r21[u], r32[u] = p21, p32
        v["t21_r"], v["t32_r"] = r21, r32
        v.update(L["const"])
        return np.column_stack([np.broadcast_to(np.asarray(v[k], float), (n,)) for k in self.lr_cols])

    # ---- MET soft term
    def _soft(self, X, rng):
        sc = self.meta["soft_scale"]
        S = self.softp
        n = len(X)
        tmag = np.expm1(X[:, 0] * sc["log_t"])
        ht = np.expm1(X[:, 1] * sc["log_ht"])
        a, b = _bin(ht, self.E["SOFT_HT"]), _bin(tmag, self.E["SOFT_T"])
        return np.column_stack([S["par_mean"][a, b] + S["par_w"][a, b] * rng.standard_normal(n),
                                S["perp_mean"][a, b] + S["perp_w"][a, b] * rng.standard_normal(n)])

    def draw(self, pool, X, k, rng):        # noqa: ARG002 - k (neighbours) is not used by the functions
        kind, c = pool
        ncol = {"sr": len(self.sr_cols), "lr": len(self.lr_cols), "soft": 2}[kind]
        if len(X) == 0:
            return np.zeros((0, ncol))
        if kind == "sr":
            return self._small(c, X, rng)
        if kind == "lr":
            return self._large(X, rng)
        return self._soft(X, rng)

    # ---- pile-up library
    def _build_pileup(self, rng):
        P = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in self.p["pileup"].items()}
        n = self.N_PILEUP_EVENTS
        mu, npv = _hist2d_draw(P["mu_npv_hist"], np.arange(0, 101, 1.0), np.arange(0.5, 101.5, 1.0), n, rng)
        npv = np.round(npv)
        imu = _bin(mu, self.E["PU_MU"])
        nj = np.zeros(n, int)
        for b in range(len(self.E["PU_MU"]) - 1):
            s = imu == b
            h = P["njet_hist"][b]
            if s.any() and h.sum() > 0:
                nj[s] = rng.choice(len(h), size=int(s.sum()), p=h / h.sum())
        m = int(nj.sum())
        pe, ae = np.asarray(P["pt_edges"]), np.asarray(P["eta_edges"])
        lpt, aeta = _hist2d_draw(P["pt_eta_hist"], np.log(pe), ae, m, rng)
        pt = np.exp(lpt)
        eta = aeta * np.where(rng.random(m) < 0.5, -1.0, 1.0)
        ie, ip = _bin(aeta, self.E["PU_ETA"]), _bin(pt, self.E["PU_PT"])
        tag = _tagscores((rng.random(m) < P["btag"]) & (aeta < 2.5))
        fch_q = np.broadcast_to(P["fch_q"], (m, len(QS)))
        v = {"pt": pt, "eta": eta, "phi": rng.uniform(-np.pi, np.pi, m),
             "m": pt * np.maximum(_qdraw(np.broadcast_to(P["mopt_q"], (m, len(QS))), rng.random(m)), 0.0),
             "jet_NNJvtPass": (rng.random(m) < P["jvt"][ie, ip]).astype(float),
             "jet_NumTrkPt500": np.round(_qdraw(np.broadcast_to(P["ntrk_q"], (m, len(QS))), rng.random(m))),
             "jet_SumPtTrkPt500": np.maximum(_qdraw(fch_q, rng.random(m)), 0.0) * pt,
             "tau_fake": (rng.random(m) < P["taufake"]).astype(float)}
        v.update(P["const"])
        for i, x in enumerate(("pu", "pc", "pb")):
            v[f"btag_DL1dv01_{x}"] = tag[:, i]
            v[f"btag_GN2v00_{x}"] = tag[:, i]
        self.pu_jets = np.column_stack([np.broadcast_to(np.asarray(v[k], float), (m,)) for k in self.pu_cols]) \
            .astype(np.float32)
        self.pu_off = np.concatenate([[0], np.cumsum(nj)]).astype(np.int64)
        self.pu_event = np.column_stack([mu, mu, npv]).astype(np.float32)


FunctionResponse.kind = "functions"
