"""The anomaly detectors of the paper, evaluated with numpy from the exported weights, and the limits per working
point (as scripts/13_limits.py).

AE and WNAE (data/detectors.npz): score of an event = the reconstruction error E(x | m) = mean_i (x_i - x'_i)^2 of
the min-max scaled features x (m_jj of the two large-R jets, tau21 and tau32 of both) given the context
m = (MET, HT); WNAE: geometric mean over the members of E_k / median_k. Trained on data of the training CR; they
never saw a signal.

CWoLa (data/cwola_<template>.npz): per template, the classifiers data vs template of the paper's SR test (k folds x M networks
per fold assignment, R assignments; features only). The data and template events were scored out of fold; a new
event was seen by none of them, so in each assignment it is placed in one fold by a random balanced split of the
model's events (as the k-fold split of the data), scored by the mean of that fold's networks, and the scores are
averaged over the assignments, as those of the data and template events. The classifiers were trained on the SR
data without any signal model; a signal really present in the data would have been learned and raised their
sensitivity, so the limit with the fixed classifiers is conservative."""
from __future__ import annotations

import numpy as np

from .stats import background_n_quantiles, cls_upper_limit, signed_z, z_discovery

BAND = ("m2", "m1", "exp", "p1", "p2")


class MLPAutoEncoder:
    def __init__(self, z, name):
        def layers(part):
            out, i = [], 0
            while f"{name}.{part}.{i}.W" in z:
                out.append((z[f"{name}.{part}.{i}.W"].astype(np.float32), z[f"{name}.{part}.{i}.b"].astype(np.float32)))
                i += 1
            return out
        self.enc, self.dec = layers("enc"), layers("dec")

    @staticmethod
    def _mlp(h, layers):
        for i, (W, b) in enumerate(layers):
            h = h @ W.T + b
            if i < len(layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def energy(self, x, c):
        zz = self._mlp(np.concatenate([x, c], 1), self.enc)
        xr = self._mlp(np.concatenate([zz, c], 1), self.dec)
        return ((x - xr) ** 2).mean(1).astype(np.float64)


class Detector:
    def __init__(self, z, spec):
        self.members = [MLPAutoEncoder(z, m) for m in spec["members"]]
        self.medians = spec.get("medians")

    def score(self, x, c, batch=65536):
        out = []
        for s in range(0, len(x), batch):
            xb, cb = x[s:s + batch], c[s:s + batch]
            if self.medians is None:
                out.append(self.members[0].energy(xb, cb))
            else:
                e = np.stack([m.energy(xb, cb) / med for m, med in zip(self.members, self.medians)])
                out.append(np.exp(np.log(np.clip(e, 1e-300, None)).mean(0)))
        return np.concatenate(out) if out else np.zeros(0)


class CWoLa:
    """the CWoLa classifiers of one template: W_i (R, K, M, in, out), b_i (R, K, M, out), float32"""

    def __init__(self, z, template, spec):
        self.W = [z[f"{template}.W{i}"] for i in range(spec["n_layers"])]
        self.b = [z[f"{template}.b{i}"] for i in range(spec["n_layers"])]
        self.R, self.K, self.M = self.W[0].shape[:3]
        self.seed = int(spec["fold_seed"])

    def folds(self, n, r):
        """fold of each of n events in assignment r: a random balanced split (fixed seed per assignment)"""
        f = np.empty(n, np.int64)
        f[np.random.default_rng([self.seed, r]).permutation(n)] = np.arange(n) % self.K
        return f

    def fold_score(self, x, r, k, batch=20000):
        """mean over the M networks of fold k, assignment r (float32, as the batched networks of the training)"""
        out = []
        for s in range(0, len(x), batch):
            h = x[s:s + batch][None]
            for i, (W, b) in enumerate(zip(self.W, self.b)):
                h = np.matmul(h, W[r, k]) + b[r, k][:, None, :]
                if i < len(self.W) - 1:
                    h = np.maximum(h, np.float32(0))
                else:
                    with np.errstate(over="ignore"):      # exp(-h) = inf gives the sigmoid's limit 0
                        h = (np.float32(1) / (np.float32(1) + np.exp(-h))).astype(np.float32)
            out.append(np.ascontiguousarray(h[..., 0]).mean(axis=0))
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def score(self, x, folds=None):
        """x: scaled features (n, d) float32; folds: optional (R, n) fold of each event (default: self.folds)"""
        n = len(x)
        out = np.zeros(n)
        for r in range(self.R):
            f = self.folds(n, r) if folds is None else np.asarray(folds[r])
            s = np.zeros(n)
            for k in range(self.K):
                m = f == k
                if m.any():
                    s[m] = self.fold_score(x[m], r, k)
            out += s
        return out / self.R


def load_cwola(data_dir, A):
    """{template: CWoLa} from data_dir/cwola_<template>.npz (templates whose file is missing are left out)"""
    spec = A.get("cwola")
    out = {}
    for t in (spec or {}).get("templates", []):
        f = data_dir / f"cwola_{t}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                out[t] = CWoLa({f"{t}.{k}": z[k] for k in z.files}, t, spec)
    return out


def load_detectors(path, A):
    z = dict(np.load(path, allow_pickle=False))
    return {d: Detector(z, spec) for d, spec in A["detectors"].items()}


def scale(f, cols, A):
    """min-max scaling of the analysis (fitted on the simulation of the training CR, no clipping)"""
    return np.column_stack([np.asarray(f[c], np.float64) * A["scaler"][c][0] + A["scaler"][c][1]
                            for c in cols]).astype(np.float32)


def limits_one(scores, w, S, wps):
    """expected (bands) and observed mu_up at the WP with the best median expected limit (scripts/13_limits.py)"""
    best = None
    for k, wp in enumerate(wps):
        s_eff = float(w[scores > wp["threshold"]].sum()) - wp["eps_model"] * S
        if s_eff <= 0:
            continue
        n_med = background_n_quantiles(wp["b"], wp["sigma_b"], (0.5,))[0]
        mu_med = cls_upper_limit(n_med, wp["b"], wp["sigma_b"]) / s_eff
        if best is None or mu_med < best[0]:
            best = (mu_med, k, s_eff)
    if best is None:
        return None
    _, k, s_eff = best
    wp = wps[k]
    qn = background_n_quantiles(wp["b"], wp["sigma_b"])
    out = {b_: cls_upper_limit(n, wp["b"], wp["sigma_b"]) / s_eff for b_, n in zip(BAND, qn)}
    out.update(obs=cls_upper_limit(wp["n_obs"], wp["b"], wp["sigma_b"]) / s_eff, wp_eps=wp["eps"], s_eff=s_eff,
               b=wp["b"], sigma_b=wp["sigma_b"], n_obs=wp["n_obs"],
               z_dev=signed_z(wp["n_obs"], wp["b"], wp["sigma_b"]))
    return out


def wp_table(scores, w, S, wps, n_sr):
    """per WP: signal above the threshold, s' = s_eps - eps_B S, expected local Z at mu = 1 (scripts/11)"""
    rows = []
    for wp in wps:
        s_eps = float(w[scores > wp["threshold"]].sum())
        n = s_eps + wp["eps_model"] * n_sr
        b = wp["eps_model"] * (n_sr + S)
        rows.append({"eps_B": wp["eps"], "threshold": wp["threshold"], "b": wp["b"], "sigma_b": wp["sigma_b"],
                     "n_obs": wp["n_obs"], "s_eps": s_eps, "eps_S": s_eps / S if S > 0 else None,
                     "s_prime": s_eps - wp["eps_model"] * S,
                     "z_exp": float(z_discovery(n, b, wp["sigma_b"] / wp["b"] * b))})
    return rows


def auc_hist(edges, hb, scores, w):
    """weighted AUC of the signal (scores, w) against a background histogram hb on edges (ties within a bin
    count one half; the first and last bins reach far below and above the background scores)"""
    if len(scores) == 0 or hb.sum() <= 0:
        return None
    hs = np.histogram(np.clip(scores, edges[0], np.nextafter(edges[-1], 0)), bins=edges, weights=w)[0]
    below = np.concatenate([[0.0], np.cumsum(hb)[:-1]])
    return float(np.sum(hs * (below + 0.5 * hb)) / (hs.sum() * hb.sum()))
