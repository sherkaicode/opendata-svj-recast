"""Collections of objects per event as flat numpy arrays with per-event counts (no awkward).

A Coll holds n events; counts[i] objects belong to event i, stored contiguously in event order in the
flat arrays of the dict v. Sorting inside an event, selecting objects and per-event reductions are done
with the event index of every object (ev)."""
from __future__ import annotations

import numpy as np


def offsets(counts):
    counts = np.asarray(counts, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(counts)])


def wrap(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


class Coll:
    def __init__(self, counts, **v):
        self.counts = np.asarray(counts, dtype=np.int64)
        self.v = {k: np.asarray(x) for k, x in v.items()}
        n = int(self.counts.sum())
        for k, x in self.v.items():
            if len(x) != n:
                raise ValueError(f"{k}: {len(x)} values for {n} objects")

    @property
    def n(self):
        return len(self.counts)

    @property
    def size(self):
        return int(self.counts.sum())

    def __getitem__(self, k):
        return self.v[k]

    def __contains__(self, k):
        return k in self.v

    def ev(self):
        return np.repeat(np.arange(self.n), self.counts)

    def off(self):
        return offsets(self.counts)

    def select(self, mask):
        """the objects with mask True (flat mask), in the same order"""
        mask = np.asarray(mask, bool)
        return Coll(np.bincount(self.ev()[mask], minlength=self.n), **{k: x[mask] for k, x in self.v.items()})

    def take(self, idx, counts):
        """objects at the flat indices idx, grouped with the given counts (idx in event order)"""
        return Coll(counts, **{k: x[idx] for k, x in self.v.items()})

    def sorted_by(self, key, descending=True):
        """objects sorted by v[key] inside each event (stable)"""
        x = self.v[key]
        o = np.lexsort((-x if descending else x, self.ev()))
        return self.take(o, self.counts)

    def events(self, sel):
        """the events with sel True (event mask or indices)"""
        sel = np.asarray(sel)
        if sel.dtype == bool:
            sel = np.flatnonzero(sel)
        off = self.off()
        cnt = self.counts[sel]
        idx = np.repeat(off[:-1][sel] - offsets(cnt)[:-1], cnt) + np.arange(int(cnt.sum()))
        return self.take(idx, cnt)

    def nth(self, key, j, fill=np.nan):
        """per event: v[key] of the j-th object (fill if fewer objects)"""
        out = np.full(self.n, fill, dtype=np.float64)
        has = self.counts > j
        out[has] = self.v[key][self.off()[:-1][has] + j]
        return out

    def sum(self, x=None, mask=None):
        """per-event sum of x (flat), optionally of the objects with mask"""
        ev = self.ev()
        w = np.asarray(x, np.float64)
        if mask is not None:
            ev, w = ev[mask], w[mask]
        return np.bincount(ev, weights=w, minlength=self.n)

    def sum32(self, x, mask=None):
        """per-event sum in float32, accumulated in object order (as awkward's ak.sum on float32 data, which the
        paper's selection used: identical results at the cut boundaries)"""
        x = np.asarray(x, np.float32)
        c = self if mask is None else self.select(mask)
        if mask is not None:
            x = x[np.asarray(mask, bool)]
        out = np.zeros(c.n, np.float32)
        start = c.off()[:-1]
        for j in range(int(c.counts.max()) if c.n else 0):
            has = c.counts > j
            out[has] = out[has] + x[start[has] + j]
        return out

    def nth32(self, key, j):
        """per event: v[key] of the j-th object as float32 (NaN if fewer objects)"""
        out = np.full(self.n, np.nan, dtype=np.float32)
        has = self.counts > j
        out[has] = self.v[key][self.off()[:-1][has] + j]
        return out

    def count(self, mask=None):
        ev = self.ev()
        if mask is not None:
            ev = ev[np.asarray(mask, bool)]
        return np.bincount(ev, minlength=self.n)

    def any(self, mask):
        return self.count(mask) > 0

    def min(self, x, fill):
        out = np.full(self.n, np.inf)
        np.minimum.at(out, self.ev(), np.asarray(x, np.float64))
        out[self.counts == 0] = fill
        return out


def concat(colls):
    """events of several Colls one after the other"""
    keys = colls[0].v.keys()
    return Coll(np.concatenate([c.counts for c in colls]),
                **{k: np.concatenate([c.v[k] for c in colls]) for k in keys})


def cartesian(na, nb):
    """all pairs (a, b) of objects in the same event, a-major (as awkward.argcartesian): flat indices"""
    na, nb = np.asarray(na, np.int64), np.asarray(nb, np.int64)
    ev_a = np.repeat(np.arange(len(na)), na)
    rep = nb[ev_a]
    ia = np.repeat(np.arange(len(ev_a)), rep)
    start = np.repeat(np.cumsum(rep) - rep, rep)
    ib = offsets(nb)[:-1][ev_a[ia]] + (np.arange(int(rep.sum())) - start)
    return ia, ib


def any_within(a_eta, a_phi, a_counts, b_eta, b_phi, b_counts, dr_max):
    """per object of a (flat): is there an object of b within dR < dr_max in the same event?"""
    out = np.zeros(int(np.sum(a_counts)), bool)
    ia, ib = cartesian(a_counts, b_counts)
    if len(ia) == 0:
        return out
    dr = np.sqrt((a_eta[ia] - b_eta[ib]) ** 2 + wrap(a_phi[ia] - b_phi[ib]) ** 2)
    out[ia[dr < dr_max]] = True
    return out
