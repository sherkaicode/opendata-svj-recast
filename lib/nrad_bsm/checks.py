"""Checks of whether the analysis suits a model: each gives a message with a level
  INFO     for the record
  WARNING  the result holds with a caveat (stated)
  SEVERE   the result should not be used for this model
The thresholds are in data/analysis.json ("checks"); they are judgement calls of the package, not calibrated
uncertainties (stated in README.md)."""
from __future__ import annotations

import numpy as np

LABEL_CLASS = {0: 0, 4: 1, 5: 2, 15: 3}

# why a cutflow step can remove most of a model, and what it means for the model
STEP_NOTE = {
    "Rivet preselection": "the Rivet routine keeps events with truth MET > {minmet:g} GeV and a leading jet above "
                          "{minjet:g} GeV; the analysis needs large invisible momentum and a hard jet",
    "NCB: lead-jet fch": "a leading jet with almost no tracks (charged fraction < 0.02) is removed as "
                         "non-collision background",
    "dead Tile": "events with a selected jet pointing at a dead Tile module are removed (about 25% of the paper's "
                 "SVJ signals)",
    "MET > 250": "the analysis needs MET > 250 GeV (trigger)",
    ">= 2 jets, leading > 250": "the analysis needs two jets and a leading jet above 250 GeV",
    ">= 2 large-R jets": "the analysis needs two large-R jets (pT > 100 GeV, |eta| < 2.0): the anomaly score is "
                         "built from their mass and substructure",
    "N_b <= 1": "events with two or more b-jets are vetoed: b-rich models are not targeted",
    "min dphi < 2": "the analysis needs a jet aligned with the MET (dphi < 2), as for semi-visible jets",
    "tau veto": "events with a hadronic tau are vetoed",
    "lepton veto": "events with an electron or muon are vetoed: a model with prompt leptons lands in the leptonic "
                   "control regions, not in the SR",
    "MET > 600, HT > 600": "the SR needs MET > 600 GeV and HT > 600 GeV",
    "sanity cuts": "events with MET > 2 TeV, HT > 4 TeV or m_jj(large-R) > 10 TeV are dropped (the background "
                   "models are not defined there)",
}


LABEL = {"ae": "AE", "wnae": "WNAE", "cwola": "CWoLa"}

class Checks:
    def __init__(self):
        self.items = []

    def add(self, level, code, msg):
        self.items.append({"level": level, "code": code, "message": msg})

    @property
    def verdict(self):
        lv = {i["level"] for i in self.items}
        return "NOT SUITABLE" if "SEVERE" in lv else ("CAUTION" if "WARNING" in lv else "OK")


def coverage_flags(tt, f, sr, trees, A):
    """per SR event: flags of the parts of the model that the simulation behind the smearing barely covers
    (as final_project/signal/coverage.py). trees: KD trees of the lookup pools (small-R per class, large-R)."""
    cv = A["coverage"]
    k = cv["k"]
    meta = A["response_scales"]
    srs, lrs = meta["small_r_scale"], meta["large_r_scale"]
    idx = np.flatnonzero(sr)
    nsr = len(idx)
    flags = {x: np.zeros(nsr, bool) for x in ("lr_far", "sr_far", "range", "tau300", "lep")}
    if nsr == 0:
        return flags
    pos = np.full(tt.n, -1)
    pos[idx] = np.arange(nsr)
    sr_trees, lr_tree = trees
    # large-R: the two jets of the features, through the truth jet they were smeared from
    tl = tt.tlj
    tidx = np.concatenate([f["lrj1_tidx"][idx], f["lrj2_tidx"][idx]])
    owner = np.concatenate([np.arange(nsr), np.arange(nsr)])
    ok = tidx >= 0
    tidx, owner = tidx[ok], owner[ok]
    if len(tidx):
        pt, eta, m = tl["pt"][tidx], tl["eta"][tidx], tl["m"][tidx]
        t1, t2, t3 = tl["tau1"][tidx], tl["tau2"][tidx], tl["tau3"][tidx]
        with np.errstate(divide="ignore", invalid="ignore"):
            r21 = np.where(t1 > 0, t2 / np.where(t1 > 0, t1, 1), -1.0)
            r32 = np.where(t2 > 0, t3 / np.where(t2 > 0, t2, 1), -1.0)
        X = np.column_stack([np.log(pt) / lrs["log_pt"], np.abs(eta) / lrs["abs_eta"],
                             np.where(r21 >= 0, r21, -0.5) / lrs["tau21"], np.where(r32 >= 0, r32, -0.5) / lrs["tau32"],
                             (m / pt) / lrs["m_over_pt"]])
        d, _ = lr_tree.query(X, k=min(k, lr_tree.n))
        far = np.asarray(d).reshape(len(X), -1)[:, -1] > cv["lr_q99"]
        flags["lr_far"][owner[far]] = True
        flags["range"][owner[pt > cv["large_r_max_truth_pt"]]] = True
    # small-R truth jets of the SR events
    tj = tt.tj
    ev = tj.ev()
    p = pos[ev]
    s = p >= 0
    pt, eta, lab, p = tj["pt"][s], tj["eta"][s], tj["label"][s], p[s]
    cls = np.zeros(len(lab), int)
    for lv, c in LABEL_CLASS.items():
        cls[lab == lv] = c
    for c in range(4):
        sc_ = (cls == c)
        mx = cv["small_r_max_truth_pt"][str(c)]
        flags["range"][p[sc_ & (pt > mx)]] = True
        q = sc_ & (pt > 30) & (np.abs(eta) < 2.8)
        tree = sr_trees[c] if sr_trees.get(c) is not None else sr_trees[0]
        if q.any():
            X = np.column_stack([np.log(pt[q]) / srs["log_pt"], np.abs(eta[q]) / srs["abs_eta"]])
            d, _ = tree.query(X, k=min(k, tree.n))
            far = np.asarray(d).reshape(len(X), -1)[:, -1] > cv["sr_far_distance"]
            flags["sr_far"][p[q][far]] = True
    flags["tau300"][p[(lab == 15) & (pt > 300)]] = True
    for coll, key in ((tt.tau, "tau300"), (tt.el, "lep"), (tt.mu, "lep")):
        pe = pos[coll.ev()]
        if key == "tau300":
            m_ = (pe >= 0) & (coll["pt"] > 300)
        else:
            m_ = (pe >= 0) & (coll["pt"] > 7) & (np.abs(coll["eta"]) < 2.5)
        flags[key][pe[m_]] = True
    return flags


def run_checks(res, A, smearing):
    """the suitability checks from the results of one model (res: dict built by run.analyse)"""
    C = Checks()
    th = A["checks"]
    S, S_raw = res["S"], res["n_sr_raw"]
    if smearing == "functions":
        C.add("INFO", "smearing", "smearing functions (the cross-check of the analysis note, Appendix D); the "
              "paper's results use the lookup smearing (default)")
    # ---- events at all
    if S_raw == 0 or S <= 0:
        C.add("SEVERE", "no_signal", "no signal event passes the SR selection: the analysis has no acceptance "
              "for this model (see the cutflow for where the events are lost)")
        return C
    # ---- signal loss along the cutflow
    rows = res["cutflow_rows"]
    for prev, cur in zip(rows[:-1], rows[1:]):
        if cur["name"] in ("all", "cleaning", "trigger") or prev["w"] <= 0:
            continue
        keep = cur["w"] / prev["w"]
        if keep < th["step_keep_warn"]:
            note = STEP_NOTE.get(cur["name"], "").format(minmet=res["rivet_min_met"], minjet=res["rivet_min_jet"])
            C.add("WARNING" if cur["name"] != "dead Tile" else "INFO", "signal_loss",
                  f"'{cur['name']}' keeps only {100 * keep:.1f}% of the signal that reached it: {note}")
    acc = S / res["sigma_L"] if res["sigma_L"] > 0 else 0.0
    lvl = "WARNING" if acc < th["acceptance_warn"] else "INFO"
    C.add(lvl, "acceptance", f"SR acceptance x efficiency {acc:.3g} ({S:.3g} of {res['sigma_L']:.4g} produced "
          f"events)" + ("; the analysis sees a very small part of this model" if lvl == "WARNING" else ""))
    # ---- statistics of the generated sample (effective size with negative weights)
    rel = res["S_err"] / S
    neff = res["n_eff_sr"]
    if neff < th["min_sr_events_severe"]:
        C.add("SEVERE", "mc_stat", f"effective number of generated SR events {neff:.0f} ({S_raw} events): the signal "
              "efficiency per working point is not measured; generate more events")
    elif neff < th["min_sr_events"] or rel > th["max_rel_stat"]:
        C.add("WARNING", "mc_stat", f"effective number of generated SR events {neff:.0f} ({S_raw} events, relative "
              f"statistical uncertainty of the SR yield {100 * rel:.0f}%); the limits do not include it: generate more "
              "events")
    elif neff < 0.5 * S_raw:
        C.add("INFO", "neg_weights", f"negative weights: effective SR sample size {neff:.0f} for {S_raw} events")
    for t, v in res["verdict"].items():
        if v.get("detector") is None:
            continue
        lim = res["detectors"][f"{v['detector']}_{t}"]["limit"]
        e = lim.get("s_eps_rel_err")
        if e is not None and e > th["wp_stat_warn"]:
            C.add("SEVERE" if e > th["wp_stat_severe"] else "WARNING", "mc_stat_wp",
                  f"{t}: the signal above the working point that sets the limit ({LABEL[v['detector']]}, eps_B "
                  f"{100 * lim['wp_eps']:g}%) has a {100 * e:.0f}% statistical uncertainty ({lim['n_mc_eps']} generated "
                  "events), not included in the limit: generate more events")
    # ---- coverage of the simulation behind the smearing
    cov = res["coverage_pct"]
    worst = cov["any"]
    parts = ", ".join(f"{lab} {cov[k]:.1f}%" for k, lab in (("lr_far", "large-R jets far from simulated jets"),
                                                             ("sr_far", "small-R jets"), ("range", "above the simulated pT range"),
                                                             ("tau300", "taus above 300 GeV"), ("lep", "prompt leptons")))
    what = ("the lookup draws the response of dissimilar simulated jets" if smearing == "lookup" else
            "the smearing functions are extrapolated beyond the simulation they were fitted to")
    msg = (f"{worst:.1f}% of the SR signal has an object that the Open Data simulation barely covers ({parts}); "
           f"there {what}, and leptons have flat efficiencies without smearing. The paper's SVJ grid: "
           f"{A['coverage']['paper_range'][0]}-{A['coverage']['paper_range'][1]}%.")
    if worst > th["coverage_severe_pct"]:
        C.add("SEVERE", "coverage", msg)
    elif worst > th["coverage_warn_pct"]:
        C.add("WARNING", "coverage", msg)
    else:
        C.add("INFO", "coverage", msg)
    # ---- signal in the regions that fix the background
    r = res["contamination_ratio"]
    if r is not None:
        txt = (f"contamination ratio r = (S/B) in the training CR / (S/B) in the SR = {r:.3g}: the background "
               "templates (Reweight, Generate) are trained on the data of the 0-lepton CR (MET or HT below 600 GeV) "
               "and would absorb part of a real signal there; the limits assume they do not")
        C.add("SEVERE" if r > th["contamination_severe"] else ("WARNING" if r > th["contamination_warn"] else "INFO"),
              "cr_contamination", txt)
    for reg, frac in res["norm_cr_fraction"].items():
        if frac > th["norm_cr_warn"]:
            C.add("SEVERE" if frac > th["norm_cr_severe"] else "WARNING", "lepton_cr",
                  f"signal / data = {100 * frac:.1f}% in {reg}, a leptonic CR that normalises W, top and Z: the "
                  "simulation behind every template would absorb this signal")
    # ---- events the analysis drops or fills in
    if res["sanity_loss"] > th["sanity_loss_warn"]:
        C.add("WARNING", "sanity_cuts", f"{100 * res['sanity_loss']:.1f}% of the signal at SR kinematics is "
              f"dropped by the sanity cuts (MET < 2 TeV, HT < 4 TeV, m_jj(large-R) < 10 TeV)")
    if res["fallback_frac"] > th["fallback_warn"]:
        C.add("WARNING", "tau_fallback", f"{100 * res['fallback_frac']:.1f}% of the SR signal has an undefined "
              "N-subjettiness ratio (a large-R jet with tau1 or tau2 = 0), replaced by a random value below the "
              "physical range as in the analysis: the score of these events is set by that convention")
    # ---- sensitivity of the scores
    aucs = [v["auc"] for v in res["detectors"].values() if v.get("auc") is not None]
    if aucs and max(abs(a - 0.5) for a in aucs) < th["auc_fragile"]:
        C.add("WARNING", "fragile", f"the anomaly scores hardly separate this model from the background "
              f"(AUC {min(aucs):.3f}-{max(aucs):.3f}): a limit rests on percent-level differences in the score "
              "shape and depends on the detector modelling (the paper's 1 TeV points changed by up to a factor 30 "
              "between the two smearings); compare with --functions or --compare-smearing")
    else:
        # the score that sets a template's limit keeps hardly more signal than background at its working point
        # (added 2026-12-21 with CWoLa: a large S excluded by a few-percent efficiency difference)
        weak = []
        for t, v in res.get("verdict", {}).items():
            if v.get("detector") is None or not res["S"]:
                continue
            lim = res["detectors"][f"{v['detector']}_{t}"]["limit"]
            ratio = lim["s_eps"] / res["S"] / lim["wp_eps"]
            if ratio < th.get("eff_ratio_fragile", 1.5):
                weak.append(f"{t} ({LABEL[v['detector']]}, eps_S/eps_B = {ratio:.2f} at eps_B {100 * lim['wp_eps']:g}%)")
        if weak:
            C.add("WARNING", "fragile", "the limit is set where the score keeps hardly more signal than background: "
                  + "; ".join(weak) + f". With S = {res['S']:.4g} against {A['n_sr_data']} data events in the SR, "
                  "the data-driven normalization absorbs most of the signal and a few-percent difference of the "
                  "score distributions decides; it depends on the detector modelling (the paper's 1 TeV points "
                  "changed by up to a factor 30 between the two smearings); compare with --compare-smearing")
    if all(v.get("limit") is None for v in res["detectors"].values()):
        C.add("WARNING", "no_limit", "no working point of any score has more signal than the data-driven "
              "normalisation absorbs: the analysis sets no limit on this model")
    if res.get("smearing_compare"):
        for key, ratio in res["smearing_compare"].items():
            if ratio is not None and not (1 / th["smearing_ratio_warn"] <= ratio <= th["smearing_ratio_warn"]):
                C.add("WARNING", "smearing", f"{key}: the expected limit changes by a factor {ratio:.2f} with the "
                      "other smearing: the result depends on the detector modelling")
    if res.get("xsec_from_user") is False and res.get("xsec_rel_err", 0) > 0.05:
        C.add("INFO", "xsec", f"cross section from the HepMC events with {100 * res['xsec_rel_err']:.1f}% "
              "uncertainty (scatter of the generation jobs); give --xsec to use your own")
    return C
