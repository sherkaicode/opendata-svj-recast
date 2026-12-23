#!/usr/bin/env python3
"""./run: test a BSM model against the NRAD analysis (ATLAS Open Data 2015+16, 36.1 fb^-1, PLB 848 (2024) 138324
selection, anomaly-detection scores against data-driven background templates). See README.md.

  ./run model.hepmc [more.hepmc ...] [options]    HepMC files of one model (Rivet runs NRAD_SVJ_TRUTH first)
  ./run results/model/rivet [options]             Rivet output of an earlier run (.jsonl[.gz] + .summary.json)
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# small matrix products (the CWoLa networks): many BLAS threads only add overhead, so 4 unless set by the user
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "lib"))

from nrad_bsm import __version__  # noqa: E402
from nrad_bsm.checks import coverage_flags, run_checks  # noqa: E402
from nrad_bsm.detectors import auc_hist, limits_one, load_cwola, load_detectors, scale, wp_table  # noqa: E402
from nrad_bsm.report import write_outputs, write_raw  # noqa: E402
from nrad_bsm.selection import CUTS, select  # noqa: E402
from nrad_bsm.smear import concat_reco, smear  # noqa: E402
from nrad_bsm.truth import concat_truth, read_jsonl, rivet_files  # noqa: E402

log = logging.getLogger("nrad_bsm")
TEMPLATES = ("Nominal", "Reweight", "Generate")
DETECTORS = ("ae", "wnae", "cwola")
HEPMC_SUFFIXES = (".hepmc", ".hepmc2", ".hepmc3", ".hep", ".hepevt")


def is_hepmc(p: Path):
    name = p.name.lower()
    for z in (".gz", ".bz2", ".xz", ".zst"):
        name = name.removesuffix(z)
    return name.endswith(HEPMC_SUFFIXES)


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="./run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="HepMC files of one model, or Rivet outputs (files or a folder)")
    ap.add_argument("--name", help="model name (default: name of the first input)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder (default ./results)")
    ap.add_argument("--xsec", type=float, help="cross section in pb (with any k-factor); default: from the HepMC events")
    for t in TEMPLATES:
        ap.add_argument(f"-{t.lower()}", f"--{t.lower()}", action="store_true",
                        help=f"{t} background template (default: all three)")
    ap.add_argument("--detectors", default=",".join(DETECTORS),
                    help="anomaly scores to use, comma separated (default ae,wnae,cwola; ae,wnae: the "
                         "autoencoders only)")
    ap.add_argument("--functions", action="store_true",
                    help="smearing functions instead of the lookup (the paper's results use the lookup)")
    ap.add_argument("--compare-smearing", action="store_true",
                    help="also smear with the other method and report how much the limits move")
    ap.add_argument("--raw", action="store_true", help="write the smeared events (events.csv.gz, objects.csv.gz)")
    ap.add_argument("--seed", type=int, default=1, help="smearing seed (default 1, as the paper)")
    ap.add_argument("--dsid", type=int, default=0, help="integer mixed into the smearing seed (the paper's grid: DSID)")
    ap.add_argument("--minmet", type=float, default=150.0, help="Rivet preselection: truth MET > MINMET GeV (default 150)")
    ap.add_argument("--minjet", type=float, default=150.0, help="... and leading jet pT > MINJET GeV (default 150)")
    ap.add_argument("--nevents", type=int, help="process at most this many events per HepMC file (rivet -n)")
    return ap.parse_args(argv)


def setup_log(path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="a")):
        h.setFormatter(fmt)
        log.addHandler(h)


# ----------------------------------------------------------------------------- Rivet
def run_rivet(files, workdir: Path, args):
    rivet = shutil.which("rivet")
    if rivet is None:
        sys.exit("rivet not found: set up your Rivet installation first (./build checks this)")
    so = PKG / "rivet" / "RivetNRAD_SVJ_TRUTH.so"
    if not so.exists():
        sys.exit(f"{so} not found: run ./build first")
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["RIVET_ANALYSIS_PATH"] = str(PKG / "rivet") + (":" + env["RIVET_ANALYSIS_PATH"]
                                                       if env.get("RIVET_ANALYSIS_PATH") else "")
    for i, f in enumerate(files):
        stem = f"{i:03d}_" + f.name.split(".")[0]
        if (workdir / f"{stem}.jsonl.summary.json").exists():
            log.info("Rivet: %s already done (delete %s to redo)", f.name, workdir / f"{stem}.jsonl.summary.json")
            continue
        # OUT must be a bare file name (rivet ends option values at "/"): run inside the output folder
        cmd = [rivet, "-q", "--ignore-beams", "-a",
               f"NRAD_SVJ_TRUTH:OUT={stem}.jsonl:MINMET={args.minmet:g}:MINJET={args.minjet:g}",
               "-o", f"{stem}.yoda", str(f.resolve())]
        if args.nevents:
            cmd[1:1] = ["-n", str(args.nevents)]
        log.info("Rivet: %s", " ".join(cmd))
        t0 = time.time()
        with open(workdir / "rivet.log", "a") as lf:
            rc = subprocess.run(cmd, cwd=workdir, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (workdir / f"{stem}.jsonl.summary.json").exists():
            for x in (f"{stem}.jsonl", f"{stem}.jsonl.summary.json"):
                (workdir / x).unlink(missing_ok=True)
            sys.exit(f"Rivet failed on {f} (exit {rc}); see {workdir / 'rivet.log'}")
        with open(workdir / f"{stem}.jsonl", "rb") as fi, gzip.open(workdir / f"{stem}.jsonl.gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        (workdir / f"{stem}.jsonl").unlink()
        (workdir / f"{stem}.yoda").unlink(missing_ok=True)
        log.info("Rivet: %s done in %.0f s", f.name, time.time() - t0)
    return [workdir]


# ----------------------------------------------------------------------------- inputs and constants
def load_analysis():
    A = json.loads((PKG / "data" / "analysis.json").read_text())
    for g in (A["geometry"],):
        if g.get("met_max") is None:
            g["met_max"] = np.inf
    return A


def load_response(kind):
    t0 = time.time()
    if kind == "functions":
        from nrad_bsm.functions import FunctionResponse
        r = FunctionResponse(PKG / "data" / "functions.json")
    else:
        from nrad_bsm.response import Response
        r = Response(PKG / "data" / "response.npz")
    log.info("%s smearing loaded in %.0f s", kind, time.time() - t0)
    return r


def bookkeeping(files, args):
    """generated events, sum of weights and cross section over the Rivet output files (as signal/smear.py)"""
    b = {"files": [], "n_events": 0, "sum_w": 0.0, "sum_w2": 0.0, "n_written": 0, "sum_w_written": 0.0,
         "xsec_pb": [], "xsec_err_pb": [], "xsec_err_jobs_pb": [], "xsec_n": []}
    for f, s in files:
        b["files"].append(f.name)
        for k in ("n_events", "sum_w", "sum_w2", "n_written", "sum_w_written"):
            b[k] += s[k]
        b["xsec_pb"].append(s.get("xsec_pb", 0.0))
        b["xsec_err_pb"].append(s.get("xsec_err_pb", 0.0))
        xs = [x for x, _, k in s.get("xsec_jobs", []) if x > 0 and k > 0]
        b["xsec_err_jobs_pb"].append(float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) >= 2 else None)
        b["xsec_n"].append(s["n_events"])
        b["min_met"], b["min_jet"] = s.get("min_met"), s.get("min_jet")
    ok = [(x, n) for x, n in zip(b["xsec_pb"], b["xsec_n"]) if x > 0 and n > 0]
    b["xsec_hepmc_pb"] = float(np.average([x for x, _ in ok], weights=[n for _, n in ok])) if ok else None
    nt = sum(b["xsec_n"])
    errs = [(n / nt) * max(e, j or 0.0) for x, e, j, n in
            zip(b["xsec_pb"], b["xsec_err_pb"], b["xsec_err_jobs_pb"], b["xsec_n"]) if x > 0 and n > 0]
    b["xsec_hepmc_err_pb"] = float(np.sqrt(np.sum(np.square(errs)))) if errs else None
    if args.xsec is not None:
        b["xsec_used_pb"], b["xsec_from_user"] = args.xsec, True
    elif b["xsec_hepmc_pb"]:
        b["xsec_used_pb"], b["xsec_from_user"] = b["xsec_hepmc_pb"], False
    else:
        sys.exit("the HepMC events carry no cross section: give it with --xsec (pb)")
    return b


# ----------------------------------------------------------------------------- analysis of one model
def analyse(files, book, resp, smearing, A, dets, bkg, templates, args, name, trees):
    t0 = time.time()
    sc = A["smear"]
    rng = np.random.default_rng([args.seed, args.dsid])
    truths, recos, offs, o = [], [], [], 0
    for f, s in files:
        if s["n_written"] == 0:
            continue
        tt = read_jsonl(f)
        truths.append(tt)
        recos.append(smear(tt, resp, sc, rng))
        offs.append(o)
        o += tt.tlj.size
        log.info("%s: %d events smeared (%s)", f.name, tt.n, smearing)
    if not truths:
        sys.exit("no event passed the Rivet preselection")
    tt, rr = concat_truth(truths), concat_reco(recos, offs)
    A["_norm"] = book["xsec_used_pb"] * A["lumi_pb"] / book["sum_w"]
    f, reg, cut = select(rr, A, name)
    log.info("selection done: %d events, SR of the analysis %d", rr.n, int(f["in_SR_analysis"].sum()))

    sr, crm = f["in_SR_analysis"], f["in_CR_analysis"]
    w = f["weight_lumi"]
    S, S_cr = float(w[sr].sum()), float(w[crm].sum())
    sw2 = float((w[sr] ** 2).sum())
    res = {"name": name, "smearing": smearing, "seed": args.seed, "dsid_seed": args.dsid, "detectors_used": list(dets),
           "n_generated": book["n_events"], "n_written": book["n_written"], "n_smeared": rr.n,
           "sigma_pb": book["xsec_used_pb"], "sigma_L": book["xsec_used_pb"] * A["lumi_pb"],
           "S": S, "S_err": float(np.sqrt(sw2)), "n_sr_raw": int(sr.sum()), "S_CR": S_cr,
           "n_eff_sr": S * S / sw2 if sw2 > 0 else 0.0,
           "rivet_min_met": book.get("min_met"), "rivet_min_jet": book.get("min_jet"),
           "xsec_from_user": book["xsec_from_user"],
           "xsec_rel_err": (book["xsec_hepmc_err_pb"] or 0) / book["xsec_hepmc_pb"] if book["xsec_hepmc_pb"] else 0}
    res["s_over_sqrt_b"] = S / np.sqrt(A["n_sr_data"])
    res["contamination_ratio"] = (S_cr / A["n_cr_data"]) / (S / A["n_sr_data"]) if S > 0 else None
    res["regions"] = {k: {"S": cut[f"region {k}"][0], "S_err": float(np.sqrt(cut[f"region {k}"][1])),
                          "n_mc": cut[f"region {k}"][2], "data": A["data_yields"].get(k)} for k in reg}
    res["norm_cr_fraction"] = {k: res["regions"][k]["S"] / A["data_yields"][k] for k in A["norm_regions"]
                               if A["data_yields"].get(k)}
    sr_kin = reg["SR"]
    w_kin = float(w[sr_kin].sum())
    res["sanity_loss"] = 1 - S / w_kin if w_kin > 0 else 0.0
    res["fallback_frac"] = float(w[sr & f["tau_fallback"]].sum() / S) if S > 0 else 0.0
    # cutflow: generated, Rivet preselection, the selection of the paper, then the SR of the analysis
    names = ["all"] + CUTS[1:] + ["lepton veto", "MET > 600, HT > 600", "sanity cuts"]
    rows = [{"name": "generated (sigma x L)", "w": res["sigma_L"], "n": book["n_events"]}]
    for k in names:
        rows.append({"name": "Rivet preselection" if k == "all" else k, "w": cut[k][0],
                     "w_err": float(np.sqrt(cut[k][1])), "n": cut[k][2]})
    res["cutflow_rows"] = rows

    # coverage of the simulation behind the smearing, for the SR events
    flags = coverage_flags(tt, f, sr, trees, A)
    ws = w[sr]
    anyf = np.zeros(int(sr.sum()), bool)
    for v in flags.values():
        anyf |= v
    res["coverage_pct"] = {k: float(ws[v].sum() / S * 100) if S > 0 else 0.0 for k, v in flags.items()}
    res["coverage_pct"]["any"] = float(ws[anyf].sum() / S * 100) if S > 0 else 0.0

    # anomaly scores and limits per template and detector (AE, WNAE: one score; CWoLa: one classifier per template,
    # SR events only)
    an = sr | crm
    fixed = {d: det for d, det in dets.items() if d != "cwola"}
    cw = {t: c_ for t, c_ in dets.get("cwola", {}).items() if t in templates}
    scores = {d: np.full(rr.n, np.nan) for d in fixed}
    if an.any() and fixed:
        x, c = scale({k: f[k][an] for k in A["features"]}, A["features"], A), \
            scale({k: f[k][an] for k in A["context"]}, A["context"], A)
        for d, det in fixed.items():
            scores[d][an] = det.score(x, c)
    for t, c_ in cw.items():
        scores[f"cwola_{t}"] = np.full(rr.n, np.nan)
        if sr.any():
            scores[f"cwola_{t}"][sr] = c_.score(scale({k: f[k][sr] for k in A["features"]}, A["features"], A))
    res["detectors"] = {}
    for t in templates:
        for d in list(fixed) + (["cwola"] if t in cw else []):
            wps = A["templates"][t][d]
            ssr = scores[f"cwola_{t}" if d == "cwola" else d][sr]
            lim = limits_one(ssr, ws, S, wps) if S > 0 and sr.sum() >= 2 else None
            if lim is not None:      # statistical precision of the signal above the chosen working point
                above = ssr > next(x["threshold"] for x in wps if x["eps"] == lim["wp_eps"])
                se, se2 = float(ws[above].sum()), float((ws[above] ** 2).sum())
                lim["s_eps"], lim["n_mc_eps"] = se, int(above.sum())
                lim["s_eps_rel_err"] = float(np.sqrt(se2) / se) if se > 0 else None
            res["detectors"][f"{d}_{t}"] = {
                "template": t, "detector": d, "limit": lim,
                "auc": auc_hist(bkg.get(f"edges.{d}.{t}", bkg.get(f"edges.{d}")), bkg[f"{t}.{d}"], ssr, ws)
                if S > 0 else None,
                "wps": wp_table(ssr, ws, S, wps, A["n_sr_data"]) if S > 0 else []}
    # verdict per template: the detector with the best expected limit (chosen before the observed counts)
    res["verdict"] = {}
    for t in templates:
        cand = [(v["limit"]["exp"], k) for k, v in res["detectors"].items() if v["template"] == t and v["limit"]]
        if not cand:
            res["verdict"][t] = {"result": "no sensitivity", "detector": None}
            continue
        _, k = min(cand)
        L = res["detectors"][k]["limit"]
        res["verdict"][t] = {"result": "EXCLUDED" if L["obs"] < 1 else "allowed", "detector": res["detectors"][k]["detector"],
                             "mu_up_obs": L["obs"], "mu_up_exp": L["exp"], "r_obs": 1 / L["obs"], "r_exp": 1 / L["exp"],
                             "sigma_up_obs_pb": L["obs"] * res["sigma_pb"], "sigma_up_exp_pb": L["exp"] * res["sigma_pb"]}
    res["seconds"] = time.time() - t0
    return res, (tt, rr, f, reg, scores)


def load_all_detectors(A, names=",".join(DETECTORS)):
    """{"ae": Detector, "wnae": Detector, "cwola": {template: CWoLa}} restricted to names"""
    want = [d.strip().lower() for d in names.split(",") if d.strip()]
    bad = [d for d in want if d not in DETECTORS]
    if bad or not want:
        sys.exit(f"--detectors: unknown {', '.join(bad) or '(none given)'}; choose from {', '.join(DETECTORS)}")
    dets = load_detectors(PKG / "data" / "detectors.npz", A)
    cw = load_cwola(PKG / "data", A)
    if cw:
        dets["cwola"] = cw
    if "cwola" in want and len(cw) < len(A.get("cwola", {}).get("templates", [])):
        log.warning("CWoLa classifiers missing for %s (data/cwola_<template>.npz): CWoLa is not used there",
                    ", ".join(t for t in A["cwola"]["templates"] if t not in cw))
    return {d: dets[d] for d in DETECTORS if d in want and d in dets}


def main(argv=None):
    args = parse_args(argv)
    templates = [t for t in TEMPLATES if getattr(args, t.lower())] or list(TEMPLATES)
    inputs = [p for p in args.inputs]
    for p in inputs:
        if not p.exists():
            sys.exit(f"{p} not found")
    name = args.name or inputs[0].name.split(".")[0]
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    setup_log(out / "log.txt")
    log.info("NRAD BSM analysis %s: model %s, inputs %s", __version__, name, " ".join(map(str, inputs)))
    log.info("options: %s", vars(args))
    hep = [p for p in inputs if p.is_file() and is_hepmc(p)]
    if hep and len(hep) != len(inputs):
        sys.exit("give either HepMC files or Rivet outputs, not both")
    src = run_rivet(hep, out / "rivet", args) if hep else inputs
    files, skipped = rivet_files(src)
    for s in skipped:
        log.warning("skipped %s: no summary (Rivet did not finish)", s)
    if not files:
        sys.exit("no Rivet output with a summary found")
    book = bookkeeping(files, args)
    log.info("%d files: %d generated events, %d after the Rivet preselection; sigma = %.6g pb (%s)",
             len(files), book["n_events"], book["n_written"], book["xsec_used_pb"],
             "--xsec" if book["xsec_from_user"] else "HepMC")
    A = load_analysis()
    dets = load_all_detectors(A, args.detectors)
    bkg = dict(np.load(PKG / "data" / "background_scores.npz"))
    smearing = "functions" if args.functions else "lookup"
    kinds = [smearing] + ([{"lookup": "functions", "functions": "lookup"}[smearing]] if args.compare_smearing else [])
    lookup = None
    results = {}
    for kind in kinds:
        if kind == "lookup":
            lookup = lookup or load_response("lookup")
            resp = lookup
        else:
            resp = load_response("functions")
            if lookup is None:          # the coverage checks use the lookup pools also for the functions
                lookup = load_response("lookup")
        results[kind] = analyse(files, book, resp, kind, A, dets, bkg, templates, args, name, lookup.trees())
        del resp
    res, ev = results[smearing]
    if args.compare_smearing:
        other = results[kinds[1]][0]
        res["smearing_compare"] = {}
        for k, v in res["detectors"].items():
            a, b = v["limit"], other["detectors"][k]["limit"]
            res["smearing_compare"][k] = (b["exp"] / a["exp"]) if a and b else None
        res["other_smearing"] = {k: other[k] for k in ("S", "verdict", "coverage_pct")}
        res["other_smearing"]["limits"] = {k: v["limit"] for k, v in other["detectors"].items()}
        res["other_smearing"]["smearing"] = kinds[1]
    checks = run_checks(res, A, smearing)
    res["checks"] = checks.items
    res["suitability"] = checks.verdict
    res["book"] = book
    res["package_version"] = __version__
    write_outputs(out, res, A, templates)
    for c in checks.items:
        (log.warning if c["level"] != "INFO" else log.info)("[%s] %s: %s", c["level"], c["code"], c["message"])
    if args.raw:
        write_raw(out, *ev, A)
        log.info("raw events written: %s, %s", out / "events.csv.gz", out / "objects.csv.gz")
    print((out / "result.txt").read_text())
    log.info("outputs in %s", out)


if __name__ == "__main__":
    main()
