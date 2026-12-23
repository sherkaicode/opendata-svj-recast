"""Output files of ./run (see README.md):
  result.txt          summary: limits per template and score, result, suitability checks
  result.json         everything in machine-readable form
  cutflow.txt         signal yield after each selection step, with the loss per step
  regions.txt         signal yield in every region of the analysis next to the data
  working_points.txt  per template and score: every working point of the background-only test
  log.txt             log of the run (also on the screen)
with --raw: events.csv.gz (one row per smeared event) and objects.csv.gz (one row per reconstructed object)."""
from __future__ import annotations

import gzip
import json
import textwrap

import numpy as np

from . import __version__

NOTE_TEMPLATE = {
    "Reweight": "main result of the paper (its exclusion plot)",
    "Generate": "comparison only: gave a false discovery in the pseudo-SR test of the paper",
    "Nominal": "comparison only: the simulation alone, which does not close in the training CR",
}
LABEL = {"ae": "AE", "wnae": "WNAE", "cwola": "CWoLa"}
LINE = "=" * 100
DASH = "-" * 100


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _g(x, fmt=".3g"):
    return "--" if x is None else format(x, fmt)


def wrap(text, indent):
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=" " * len(indent))


def write_outputs(out, res, A, templates):
    b = res["book"]
    L = []
    L += [LINE, f" NRAD BSM analysis {__version__}: model {res['name']}",
          f" {A['paper']['data']}; selection of {A['paper']['selection']}", LINE]
    xs_src = "--xsec" if b["xsec_from_user"] else "HepMC events"
    L.append(f" Cross section      : {res['sigma_pb']:.4g} pb ({xs_src}); produced in the data: "
             f"{res['sigma_L']:.4g} events (sigma x L)")
    L.append(f" Generated events   : {b['n_events']} ({b['n_written']} after the Rivet preselection: truth MET > "
             f"{res['rivet_min_met']:g} GeV, leading jet > {res['rivet_min_jet']:g} GeV)")
    L.append(f" Smearing           : {res['smearing']}" + (" (paper default)" if res["smearing"] == "lookup" else
                                                           " (cross-check method; the paper uses the lookup)")
             + f", seed {res['seed']}")
    L.append(f" SR yield           : S = {res['S']:.4g} +- {res['S_err']:.2g} ({res['n_sr_raw']} generated events); "
             f"data in the SR: {A['n_sr_data']}; S/sqrt(N) = {res['s_over_sqrt_b']:.3g}")
    r = res["contamination_ratio"]
    L.append(f" Training CR yield  : {res['S_CR']:.4g} (data {A['n_cr_data']}); contamination ratio r = {_g(r)}")
    L.append(DASH)
    L.append(" 95% CL upper limits on the signal strength mu = sigma / sigma_model (CLs), at the working point (WP)")
    L.append(" with the best expected limit; s' = signal above the WP threshold minus the part the data-driven")
    L.append(" normalization absorbs; b, n_obs = background and data counts above the threshold.")
    L.append("")
    L.append(f" {'template':9s} {'score':5s} {'WP eps_B':>8s} {'s_prime':>9s} {'b +- sigma_b':>15s} {'n_obs':>6s} "
             f"{'mu_up obs':>10s} {'mu_up exp [-1s, +1s]':>24s} {'r_obs':>7s} {'AUC':>6s}")
    for t in templates:
        for d in ("ae", "wnae", "cwola"):
            v = res["detectors"].get(f"{d}_{t}")
            if v is None:
                continue
            lim = v["limit"]
            if lim is None:
                L.append(f" {t:9s} {LABEL[d]:5s} {'no sensitive working point':>45s} {'':>51s} {_g(v['auc'], '.3f'):>6s}")
                continue
            band = f"{lim['exp']:.3g} [{lim['m1']:.3g}, {lim['p1']:.3g}]"
            L.append(f" {t:9s} {LABEL[d]:5s} {100 * lim['wp_eps']:>7g}% {lim['s_eff']:9.3g} "
                     f"{lim['b']:>7.1f} +- {lim['sigma_b']:<5.1f} {lim['n_obs']:6d} {lim['obs']:10.3g} {band:>24s} "
                     f"{1 / lim['obs']:7.3g} {_g(v['auc'], '.3f'):>6s}")
    L.append(DASH)
    L.append(" Result per template (score with the best expected limit, chosen before the observed counts;")
    L.append(" excluded if mu_up < 1, i.e. r = 1/mu_up > 1):")
    for t in templates:
        v = res["verdict"][t]
        if v["detector"] is None:
            L.append(f"   {t:9s} no sensitivity      ({NOTE_TEMPLATE[t]})")
            continue
        L.append(f"   {t:9s} {v['result']:9s} {LABEL[v['detector']]:5s} mu_up obs {v['mu_up_obs']:.3g} (r = "
                 f"{v['r_obs']:.3g}), exp {v['mu_up_exp']:.3g}; sigma_up obs {v['sigma_up_obs_pb']:.3g} pb, "
                 f"exp {v['sigma_up_exp_pb']:.3g} pb")
        L.append(f"   {'':9s} ({NOTE_TEMPLATE[t]})")
    if res.get("smearing_compare"):
        o = res["other_smearing"]
        L.append(DASH)
        L.append(f" Other smearing ({o['smearing']}): S = {o['S']:.4g}; expected limit (other / this):")
        L.append("   " + ", ".join(f"{LABEL[k.split('_')[0]]} {k.split('_', 1)[1]} {_g(v, '.2f')}"
                                   for k, v in res["smearing_compare"].items()))
    L.append(DASH)
    n_w = sum(c["level"] == "WARNING" for c in res["checks"])
    n_s = sum(c["level"] == "SEVERE" for c in res["checks"])
    L.append(f" Suitability of the analysis for this model: {res['suitability']}"
             f"  ({n_s} severe, {n_w} warnings; details in log.txt)")
    for c in sorted(res["checks"], key=lambda c: {"SEVERE": 0, "WARNING": 1, "INFO": 2}[c["level"]]):
        L.append(wrap(c["message"], f"   [{c['level']}] "))
    L.append(DASH)
    used = res.get("detectors_used", [])
    if "cwola" in used:
        L.append(wrap("CWoLa: the classifiers data vs template of the paper's SR test, kept fixed; trained without "
                      "this model, they give a conservative limit (a signal really in the data would have been "
                      "learned). The paper shows each score's limits separately; ./run --detectors ae,wnae restricts the "
                      "verdict to the autoencoders.",
                      " "))
    elif used:
        L.append(f" Scores used: {', '.join(LABEL[d] for d in used)}")
    L.append(wrap("Not included: systematic uncertainties of the signal (cross section, PDFs, detector response, "
                  "MC statistics). The verdict concerns the SR only: signal in the training CR is a known limitation "
                  "of the method (contamination ratio above).", " "))
    L.append(LINE)
    (out / "result.txt").write_text("\n".join(L) + "\n")

    # cutflow
    C = [f"Cutflow of model {res['name']} ({res['smearing']} smearing): weighted events in {A['paper']['lumi']} "
         "and generated events; efficiency of each step relative to the previous one and to sigma x L",
         f"{'step':28s} {'events':>12s} {'+-':>9s} {'generated':>10s} {'step eff':>9s} {'cumulative':>11s}"]
    rows = res["cutflow_rows"]
    prev = None
    for row in rows:
        step = row["w"] / prev if prev else None
        C.append(f"{row['name']:28s} {row['w']:12.4g} {_g(row.get('w_err'), '9.2g'):>9s} {row['n']:10d} "
                 f"{_g(step, '9.3f') if step is not None else '':>9s} {row['w'] / rows[0]['w']:11.4g}")
        prev = row["w"]
    C.append(f"SR of the analysis: S = {res['S']:.4g}; the rows up to 'tau veto' are those of the paper's cutflow")
    (out / "cutflow.txt").write_text("\n".join(C) + "\n")

    # regions
    R = [f"Signal yields of model {res['name']} in the regions of the analysis (before the sanity cuts) and data",
         f"{'region':12s} {'signal':>10s} {'+-':>8s} {'generated':>10s} {'data':>9s} {'signal/data':>12s}"]
    for k, v in res["regions"].items():
        d = v["data"]
        R.append(f"{k:12s} {v['S']:10.4g} {v['S_err']:8.2g} {v['n_mc']:10d} {_g(d, '9.0f'):>9s} "
                 f"{_g(v['S'] / d if d else None, '12.3g'):>12s}")
    R.append("SR, CR0L: zero-lepton; CR1L, CR1L1B, CR2L: muon CRs of PLB 848 (2024) 138324 (suffix _R5: MET > 300 "
             "GeV, used to normalise W, top and Z); VRMJ: multijet validation region")
    (out / "regions.txt").write_text("\n".join(R) + "\n")

    # working points
    W = [f"Working points of the background-only test (b, sigma_b, n_obs from the paper) and the signal of model "
         f"{res['name']}: s_eps above the threshold, s' = s_eps - eps_B S, eps_S, expected local Z at mu = 1"]
    for k, v in res["detectors"].items():
        W.append("")
        W.append(f"{v['template']} template, {LABEL[v['detector']]} score (signal AUC {_g(v['auc'], '.3f')})")
        W.append(f"{'eps_B':>7s} {'threshold':>11s} {'b':>9s} {'sigma_b':>8s} {'n_obs':>6s} {'s_eps':>10s} "
                 f"{'s_prime':>10s} {'eps_S':>8s} {'Z_exp':>7s}")
        for w in v["wps"]:
            W.append(f"{100 * w['eps_B']:6g}% {w['threshold']:11.5g} {w['b']:9.2f} {w['sigma_b']:8.2f} "
                     f"{w['n_obs']:6d} {w['s_eps']:10.4g} {w['s_prime']:10.4g} {_g(w['eps_S'], '8.4f'):>8s} "
                     f"{w['z_exp']:7.2f}")
    (out / "working_points.txt").write_text("\n".join(W) + "\n")
    (out / "result.json").write_text(json.dumps(_jsonable(res), indent=1))


def _savetxt(path, cols, fmts):
    names = list(cols)
    arr = np.column_stack([np.asarray(cols[c], np.float64) for c in names]) if names else np.zeros((0, 0))
    with gzip.open(path, "wt") as fh:
        np.savetxt(fh, arr, fmt=[fmts[c] for c in names], delimiter=",", header=",".join(names), comments="")


def write_raw(out, tt, rr, f, reg, scores, A):
    """events.csv.gz: per smeared event the analysis quantities, region flags, weight and scores (NaN outside the
    analysis sample); objects.csv.gz: per reconstructed object (after smearing, before any selection)"""
    n = rr.n
    cols = {"event": np.arange(n), "weight_lumi": f["weight_lumi"], "truth_met": rr.ev["truth_met"]}
    for k in ("met", "met_phi", "ht", "lead_pt", "lead_eta", "n_jets", "n_b", "n_lrj", "n_ele", "n_mu", "n_tau",
              "mjj", "min_dphi", "lead_fch", "mjj_lr", "lrj1_pt", "lrj1_eta", "lrj1_phi", "lrj1_m", "lrj2_pt",
              "lrj2_eta", "lrj2_phi", "lrj2_m", "tau21_j1", "tau32_j1", "tau21_j2", "tau32_j2", "tau_fallback",
              "dead_tile", "sane", "in_SR_analysis", "in_CR_analysis"):
        cols[k] = f[k]
    for k, v in reg.items():
        cols[f"region_{k}"] = v
    for d, s in scores.items():
        cols[f"score_{d}"] = s
    ints = {"event", "n_jets", "n_b", "n_lrj", "n_ele", "n_mu", "n_tau", "tau_fallback", "dead_tile", "sane",
            "in_SR_analysis", "in_CR_analysis"} | {f"region_{k}" for k in reg}
    _savetxt(out / "events.csv.gz", cols, {c: ("%d" if c in ints else "%.9g") for c in cols})
    # objects: type 0 jet (R=0.4), 1 large-R jet, 2 electron, 3 muon, 4 tau candidate
    parts = []
    for t, (name, keys) in enumerate((("jets", ("pt", "eta", "phi", "m")), ("ljets", ("pt", "eta", "phi", "m")),
                                      ("ele", ("pt", "eta", "phi")), ("mu", ("pt", "eta", "phi")),
                                      ("taus", ("pt", "eta", "phi")))):
        c = rr.c[name]
        k = c.size
        d = {"event": c.ev(), "type": np.full(k, t)}
        for x in ("pt", "eta", "phi", "m"):
            d[x] = c[x] if x in keys else np.full(k, np.nan)
        d["charge"] = c["charge"] if "charge" in c else np.full(k, np.nan)
        d["jvt_pass"] = c["jvt"] if name == "jets" else np.full(k, np.nan)
        if name == "jets":
            fc = A["selection"]["btag_fc"]
            with np.errstate(divide="ignore", invalid="ignore"):
                d["dl1d_db"] = np.log(c["pb"] / (fc * c["pc"] + (1 - fc) * c["pu"] + 1e-10) + 1e-30)
            d["truth_label"] = c["label"]
        else:
            d["dl1d_db"], d["truth_label"] = np.full(k, np.nan), np.full(k, np.nan)
        if name == "ljets":
            with np.errstate(divide="ignore", invalid="ignore"):
                d["tau21"] = np.where(c["tau1"] > 0, c["tau2"] / c["tau1"], np.nan)
                d["tau32"] = np.where(c["tau2"] > 0, c["tau3"] / c["tau2"], np.nan)
        else:
            d["tau21"], d["tau32"] = np.full(k, np.nan), np.full(k, np.nan)
        parts.append(d)
    keys = list(parts[0])
    allc = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    o = np.lexsort((allc["type"], allc["event"]))
    allc = {k: v[o] for k, v in allc.items()}
    _savetxt(out / "objects.csv.gz", allc, {c: ("%d" if c in ("event", "type") else "%.9g") for c in allc})
