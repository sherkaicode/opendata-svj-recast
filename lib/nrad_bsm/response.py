"""The lookup smearing of the paper (response.npz): pools of truth objects of the ATLAS Open Data simulation,
matched to their reconstructed partners. A truth object of the model takes the response of one of its k nearest
pool objects (scaled kinematic and substructure variables), drawn at random. Same code as
final_project/signal/common.py:Response."""
from __future__ import annotations

import json

import numpy as np


class Response:
    """Pools of matched truth objects with their detector response (response.npz)."""

    kind = "lookup"

    def __init__(self, path):
        from scipy.spatial import cKDTree
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.sr = {}
        for c in range(4):
            X = z[f"sr_X_{c}"]
            self.sr[c] = (cKDTree(X), z[f"sr_Y_{c}"]) if len(X) else None
        if self.sr[0] is None:
            raise ValueError("response has no light-flavour jets")
        self.lr = (cKDTree(z["lr_X"]), z["lr_Y"])
        self.soft = (cKDTree(z["soft_X"]), z["soft_Y"])
        self.pu_off, self.pu_jets = z["pu_offsets"], z["pu_jets"]
        self.pu_event = z["pu_event"]   # mu_avg, mu_act, n_pv per pool event
        self.sr_cols, self.lr_cols, self.pu_cols = self.meta["sr_cols"], self.meta["lr_cols"], self.meta["pu_cols"]

    @staticmethod
    def draw(pool, X, k, rng):
        tree, Y = pool
        if len(X) == 0:
            return np.zeros((0, Y.shape[1]))
        kk = int(min(k, tree.n))
        _, idx = tree.query(X, k=kk)
        idx = np.asarray(idx).reshape(len(X), kk)
        return Y[idx[np.arange(len(X)), rng.integers(0, kk, len(X))]]

    def trees(self):
        """KD trees of the pools (small-R per flavour class, large-R), for the coverage checks"""
        return {c: (p[0] if p is not None else None) for c, p in self.sr.items()}, self.lr[0]
