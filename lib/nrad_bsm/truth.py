"""Truth events from the JSON-lines output of the Rivet routine NRAD_SVJ_TRUTH (one line per event).

Fields of a line: w (event weight), nonint / dark / u (x, y), and the object lists tj (pt, eta, phi, m, flavour
label), tlj (pt, eta, phi, m, tau1, tau2, tau3), el / mu (pt, eta, phi, charge), tau (pt, eta, phi, n prongs);
GeV. Each output file has a summary <file>.summary.json with the number of generated events, the sum of the
weights of ALL generated events (the Rivet preselection counts as part of the efficiency) and the cross section
found in the HepMC events."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .jagged import Coll, concat

FIELDS = {"tj": ("pt", "eta", "phi", "m", "label"), "tlj": ("pt", "eta", "phi", "m", "tau1", "tau2", "tau3"),
          "el": ("pt", "eta", "phi", "charge"), "mu": ("pt", "eta", "phi", "charge"),
          "tau": ("pt", "eta", "phi", "nprong")}
EVENT = ("weight", "nonint_x", "nonint_y", "dark_x", "dark_y", "u_x", "u_y")


class Truth:
    """n events: per-event arrays ev[...] and object collections (Coll) tj, tlj, el, mu, tau"""

    def __init__(self, ev, colls):
        self.ev, self.c = ev, colls
        self.n = len(ev["weight"])

    def __getattr__(self, k):
        c = self.__dict__.get("c", {})
        if k in c:
            return c[k]
        raise AttributeError(k)


def read_jsonl(path) -> Truth:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    ev = {k: [] for k in EVENT}
    rows = {k: [] for k in FIELDS}
    cnt = {k: [] for k in FIELDS}
    with op(path, "rt") as fh:
        for line in fh:
            if not line.strip():
                continue
            e = json.loads(line)
            ev["weight"].append(e.get("w") if e.get("w") is not None else 0.0)
            for k in ("nonint", "dark", "u"):
                xy = e.get(k) or [0.0, 0.0]
                ev[f"{k}_x"].append(xy[0] if xy[0] is not None else 0.0)
                ev[f"{k}_y"].append(xy[1] if xy[1] is not None else 0.0)
            for k in FIELDS:
                objs = e.get(k) or []
                cnt[k].append(len(objs))
                rows[k].extend(objs)
    ev = {k: np.asarray(v, np.float64) for k, v in ev.items()}
    colls = {}
    for k, names in FIELDS.items():
        a = np.array(rows[k], dtype=np.float64).reshape(-1, len(names))   # null -> NaN
        v = {nm: a[:, i] for i, nm in enumerate(names)}
        if "label" in v:
            v["label"] = np.nan_to_num(v["label"]).astype(np.int32)
        colls[k] = Coll(cnt[k], **v)
    return Truth(ev, colls)


def concat_truth(parts):
    ev = {k: np.concatenate([p.ev[k] for p in parts]) for k in parts[0].ev}
    return Truth(ev, {k: concat([p.c[k] for p in parts]) for k in parts[0].c})


def rivet_files(src):
    """(jsonl file, summary) pairs of a folder or of single files, in the order of the paper's chain
    (sorted file names); files without a summary (Rivet run not finished) are skipped with a message"""
    src = [Path(s) for s in src]
    files = []
    for s in src:
        if s.is_dir():
            files += list(s.glob("*.jsonl")) + list(s.glob("*.jsonl.gz"))
        else:
            files.append(s)
    out, skipped = [], []
    for f in sorted(files):
        sj = f.with_name(f.name.removesuffix(".gz") + ".summary.json")
        if not sj.exists():
            skipped.append(f.name)
            continue
        out.append((f, json.loads(sj.read_text())))
    return out, skipped
