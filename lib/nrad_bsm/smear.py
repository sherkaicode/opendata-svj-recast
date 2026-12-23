"""Truth events -> reconstructed-level events (numpy port of final_project/signal/common.py:smear).

The random draws are made in the same order as in the paper's chain, so the same truth file, seed and smearing
give the same events. Stored values are rounded to float32 as in the skim layout the paper's selection read.
Extra per large-R jet: tidx, the flat index of its truth jet (coverage checks)."""
from __future__ import annotations

import numpy as np

from .jagged import Coll, offsets, wrap

LABEL_CLASS = {0: 0, 4: 1, 5: 2, 15: 3}   # light, c, b, tau (HadronConeExclTruthLabelID)
UNDEF = -1.0
F32 = np.float32


def ratio(num, den):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    out = np.full(len(num), UNDEF)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def small_r_features(pt, eta, scale):
    return np.column_stack([np.log(np.maximum(pt, 1e-3)) / scale["log_pt"], np.abs(eta) / scale["abs_eta"]])


def large_r_features(pt, eta, m, t21, t32, scale):
    f21 = np.where(t21 >= 0, t21, -0.5)
    f32 = np.where(t32 >= 0, t32, -0.5)
    return np.column_stack([np.log(np.maximum(pt, 1e-3)) / scale["log_pt"], np.abs(eta) / scale["abs_eta"],
                            f21 / scale["tau21"], f32 / scale["tau32"],
                            (m / np.maximum(pt, 1e-3)) / scale["m_over_pt"]])


def soft_features(tmag, ht, scale):
    return np.column_stack([np.log1p(tmag) / scale["log_t"], np.log1p(ht) / scale["log_ht"]])


def truth_ht(tt):
    tj = tt.tj
    return tj.sum(tj["pt"], (tj["pt"] > 20) & (np.abs(tj["eta"]) < 2.8))


def _smear_ratio(t, nb_t, nb_r, mode="shift"):
    out = np.where(nb_r >= 0, nb_r, UNDEF)
    if mode == "neighbour":
        return out
    shift = (t >= 0) & (nb_t >= 0) & (nb_r >= 0)
    return np.where(shift, np.clip(t + nb_r - nb_t, 0.0, 1.5), out)


class Reco:
    """reconstructed-level events: collections jets, taus, ele, mu, ljets and per-event arrays ev"""

    def __init__(self, colls, ev):
        self.c, self.ev = colls, ev
        self.n = len(ev["mc_weight"])

    def __getattr__(self, k):
        c = self.__dict__.get("c", {})
        if k in c:
            return c[k]
        raise AttributeError(k)


def smear(tt, resp, sc, rng):
    """smear one truth file (Truth) with the response (lookup Response or FunctionResponse); sc: smear config"""
    k = sc["k_neighbours"]
    meta = resp.meta
    n = tt.n
    colls = {}

    # ---------------------------------------------------------------- small-R jets
    tj = tt.tj
    cnt = tj.counts
    pt, eta, phi, m = tj["pt"], tj["eta"], tj["phi"], tj["m"]
    lab = tj["label"].astype(int)
    cls = np.zeros(len(lab), int)
    for lv, c in LABEL_CLASS.items():
        cls[lab == lv] = c
    X = small_r_features(pt, eta, meta["small_r_scale"])
    Y = np.zeros((len(pt), len(resp.sr_cols)))
    for c in range(4):
        s = cls == c
        Y[s] = resp.draw(resp.sr[c] if resp.sr[c] is not None else resp.sr[0], X[s], k, rng)
    col = {c: Y[:, i] for i, c in enumerate(resp.sr_cols)}
    keep = col["matched"] > 0.5
    attr = resp.sr_cols[5:]
    jets = {"pt": pt * col["r_pt"], "eta": eta + np.sign(eta) * col["deta"], "phi": wrap(phi + col["dphi"]),
            "m": np.maximum(m + col["dmpt"] * pt, 0.0)}
    for c in attr:
        jets[c] = col[c]
    jets["label"] = lab.astype(float)
    ev = np.repeat(np.arange(n), cnt)[keep]
    jets = {kk: v[keep] for kk, v in jets.items()}

    # pile-up jets and pile-up conditions of a random simulated event
    pick = rng.integers(0, len(resp.pu_event), n)
    if sc.get("overlay_pileup_jets", True):
        lo, hi = resp.pu_off[pick], resp.pu_off[pick + 1]
        npu = hi - lo
        rows = np.repeat(lo - offsets(npu)[:-1], npu) + np.arange(int(npu.sum()))
        P = resp.pu_jets[rows]
        pcol = {c: P[:, i] for i, c in enumerate(resp.pu_cols)}
        ev = np.concatenate([ev, np.repeat(np.arange(n), npu)])
        for kk in jets:
            jets[kk] = np.concatenate([jets[kk], pcol[kk] if kk in pcol else np.full(len(P), -1.0)])
    # every electron is also a jet in PHYSLITE (removed by the overlap removal only if identified); the truth
    # jets exclude prompt electrons, so they are added as jets with electromagnetic, non-b-tagged attributes
    e = tt.el
    se = e["pt"] > 20
    if se.any():
        ne = int(se.sum())
        ejet = {"pt": e["pt"][se], "eta": e["eta"][se], "phi": e["phi"][se], "m": np.zeros(ne),
                "label": np.full(ne, 11.0), "tau_fake": np.zeros(ne)}
        attr_e = {"NNJvtPass": 1.0, "DFCommonJets_fJvt": 0.0, "EMFrac": 1.0, "Timing": 0.0, "NumTrkPt500": 1.0,
                  "DL1dv01_pu": 1.0, "DL1dv01_pc": 0.0, "DL1dv01_pb": 0.0, "GN2v00_pu": 1.0, "GN2v00_pc": 0.0,
                  "GN2v00_pb": 0.0}
        for a_, v_ in attr_e.items():
            key = f"jet_{a_}" if f"jet_{a_}" in jets else f"btag_{a_}"
            ejet[key] = np.full(ne, v_)
        ejet["jet_SumPtTrkPt500"] = e["pt"][se]
        ev = np.concatenate([ev, np.repeat(np.arange(n), e.counts)[se]])
        for kk in jets:
            jets[kk] = np.concatenate([jets[kk], ejet[kk]])
    order = np.argsort(ev, kind="stable")
    ev = ev[order]
    jets = {kk: v[order] for kk, v in jets.items()}
    njet = np.bincount(ev, minlength=n)
    colls["jets"] = Coll(njet, pt=jets["pt"].astype(F32), eta=jets["eta"].astype(F32), phi=jets["phi"].astype(F32),
                         m=jets["m"].astype(F32), jvt=jets["jet_NNJvtPass"].astype(np.int32),
                         ntrk=jets["jet_NumTrkPt500"].astype(np.int32),
                         sumpttrk=jets["jet_SumPtTrkPt500"].astype(F32),
                         pu=jets["btag_DL1dv01_pu"].astype(F32), pc=jets["btag_DL1dv01_pc"].astype(F32),
                         pb=jets["btag_DL1dv01_pb"].astype(F32), label=jets["label"].astype(np.int32))

    # ---------------------------------------------------------------- taus (DeepSet Medium candidates in jets)
    fake = jets["tau_fake"] > 0.5
    t_ev = ev[fake]
    o = np.argsort(t_ev, kind="stable")
    colls["taus"] = Coll(np.bincount(t_ev, minlength=n), **{kk: jets[kk][fake][o].astype(F32)
                                                             for kk in ("pt", "eta", "phi")})

    # ---------------------------------------------------------------- leptons (truth, flat efficiencies)
    for src, name, eff, eta_max in ((tt.el, "ele", sc["eff_electron"], 2.47), (tt.mu, "mu", sc["eff_muon"], 2.5)):
        r = rng.random(src.size)
        s = (src["pt"] > 7) & (np.abs(src["eta"]) < eta_max) & (r < eff)
        colls[name] = src.select(s)
        colls[name] = Coll(colls[name].counts, **{kk: colls[name][kk].astype(F32)
                                                 for kk in ("pt", "eta", "phi", "charge")})

    # ---------------------------------------------------------------- large-R jets
    tl = tt.tlj
    cnt = tl.counts
    pt, eta, phi, m = tl["pt"], tl["eta"], tl["phi"], tl["m"]
    t21, t32 = ratio(tl["tau2"], tl["tau1"]), ratio(tl["tau3"], tl["tau2"])
    Y = resp.draw(resp.lr, large_r_features(pt, eta, m, t21, t32, meta["large_r_scale"]), k, rng)
    col = {c: Y[:, i] for i, c in enumerate(resp.lr_cols)}
    keep = col["matched"] > 0.5
    pts = pt * col["r_pt"]
    mode = sc.get("nsub_mode", "neighbour")
    s21 = _smear_ratio(t21, col["t21_t"], col["t21_r"], mode)
    s32 = _smear_ratio(t32, col["t32_t"], col["t32_r"], mode)
    s21 = np.where((s32 < 0) & (s21 >= 0), 0.0, s21)   # undefined tau32 means tau2 = 0
    tau1 = np.where(s21 >= 0, 1.0, 0.0)
    tau2 = np.where(s21 >= 0, s21, np.where(s32 >= 0, 1.0, 0.0))
    tau3 = np.where(s32 >= 0, s32 * tau2, 0.0)
    lj = {"pt": pts, "eta": eta + np.sign(eta) * col["deta"], "phi": wrap(phi + col["dphi"]),
          "m": np.maximum(m + col["dmpt"] * pt, 0.0), "tau1": tau1, "tau2": tau2, "tau3": tau3}
    nlj = np.bincount(np.repeat(np.arange(n), cnt)[keep], minlength=n)
    colls["ljets"] = Coll(nlj, **{kk: v[keep].astype(F32) for kk, v in lj.items()},
                          tidx=np.flatnonzero(keep).astype(np.int64))

    # ---------------------------------------------------------------- MET track soft term
    tx, ty = -tt.ev["u_x"], -tt.ev["u_y"]
    tmag = np.hypot(tx, ty)
    Y = resp.draw(resp.soft, soft_features(tmag, truth_ht(tt), meta["soft_scale"]), k, rng)
    ang = np.where(tmag > 1e-6, np.arctan2(ty, tx), rng.uniform(-np.pi, np.pi, n))
    ux, uy = np.cos(ang), np.sin(ang)
    sx = Y[:, 0] * ux - Y[:, 1] * uy
    sy = Y[:, 0] * uy + Y[:, 1] * ux

    # ---------------------------------------------------------------- event
    pe = resp.pu_event[pick]
    evd = {"soft_x": sx.astype(F32), "soft_y": sy.astype(F32), "mu_avg": pe[:, 0].astype(F32),
           "n_pv": pe[:, 2].astype(np.int32), "mc_weight": tt.ev["weight"].astype(F32),
           "truth_met": np.hypot(tt.ev["nonint_x"], tt.ev["nonint_y"]).astype(F32)}
    return Reco(colls, evd)


def concat_reco(parts, tlj_offsets):
    """events of several smeared files one after the other; tidx shifted to the concatenated truth"""
    from .jagged import concat
    colls = {}
    for k in parts[0].c:
        if k == "ljets":
            shifted = [Coll(p.c[k].counts, **{**p.c[k].v, "tidx": p.c[k]["tidx"] + o})
                       for p, o in zip(parts, tlj_offsets)]
            colls[k] = concat(shifted)
        else:
            colls[k] = concat([p.c[k] for p in parts])
    ev = {k: np.concatenate([p.ev[k] for p in parts]) for k in parts[0].ev}
    return Reco(colls, ev)
