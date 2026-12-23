# Copied unchanged (below this line) from final_project/model_scripts/stats.py.
"""Counting statistics for the CWoLa null-hypothesis test (replaces the broken
statistics cells of 5_NRAD_Anomaly_ver2.ipynb, audit T2).

For a working point with background efficiency eps, the threshold t is the
(1 - eps) weighted quantile of the background-model score distribution; the
expected background in data is b = eps * N_data(SR) and the observed count is
n = #{data : s > t}. Background uncertainty sigma_b is a Gaussian nuisance.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from scipy.optimize import brentq


def p_to_z(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0)
    return st.norm.isf(p)


def z_to_p(z):
    return st.norm.sf(np.asarray(z, dtype=np.float64))


def z_discovery(n, b, sigma_b):
    """Asymptotic significance for n observed over b +- sigma_b (Cowan et al.,
    profile likelihood with a Gaussian-constrained background, the 'Z_A' formula).
    Signed: negative for deficits."""
    n = np.asarray(n, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s2 = np.asarray(sigma_b, dtype=np.float64) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        nn = np.where(n > 0, n, 1e-12)
        t1 = nn * np.log(nn * (b + s2) / (b * b + nn * s2))
        t2 = np.where(s2 > 0, (b * b / np.where(s2 > 0, s2, 1)) * np.log1p(s2 * (nn - b) / (b * (b + s2))), nn - b)
        z = np.sqrt(np.clip(2.0 * (t1 - t2), 0, None))
    return np.where(n >= b, z, -z)


def hybrid_pvalue(n, b, sigma_b, n_toys=2_000_000, rng=None):
    """One-sided p-value P(N >= n) with N ~ Poisson(b'), b' ~ Normal(b, sigma_b)
    truncated at 0 (Cousins-Highland hybrid). Returns (p, p_stat_unc)."""
    rng = np.random.default_rng(1) if rng is None else rng
    bp = rng.normal(b, sigma_b, n_toys) if sigma_b > 0 else np.full(n_toys, float(b))
    bp = np.clip(bp, 1e-9, None)
    # P(N >= n | b') computed analytically to avoid toy noise in the tail
    pr = st.poisson.sf(n - 1, bp)
    p = float(pr.mean())
    return p, float(pr.std() / np.sqrt(n_toys))


def efficiency_stat_unc(scores, weights, threshold) -> float:
    """Binomial-like uncertainty of a weighted efficiency eps = W_pass / W_tot."""
    s = np.asarray(scores)
    w = np.asarray(weights, dtype=np.float64)
    m = s > threshold
    wt = w.sum()
    eps = w[m].sum() / wt
    var = ((1 - eps) ** 2 * np.sum(w[m] ** 2) + eps ** 2 * np.sum(w[~m] ** 2)) / wt ** 2
    return float(np.sqrt(var))


def global_pvalue(n_obs, b, sigma_b, n_data, n_toys=200_000, rng=None):
    """Look-elsewhere correction over nested working points.

    Toys: in each toy the background expectation above every threshold is
    fluctuated *coherently*, lambda_k = b_k (1 + r_k z) with one z ~ N(0, 1) per toy
    and r_k = sigma_k / b_k, so that the toy spread reproduces sigma_b at every WP
    and the (dominant, shape-like) non-closure term is fully correlated across the
    nested WPs. The disjoint score bins between consecutive thresholds are then
    Poisson-fluctuated independently and summed back into one count per WP.
    The test statistic is max_k Z_A,k with the nominal b, sigma_b.
    Returns (p_global, Z_global, t_obs)."""
    rng = np.random.default_rng(2) if rng is None else rng
    b = np.asarray(b, dtype=np.float64)
    sb = np.asarray(sigma_b, dtype=np.float64)
    order = np.argsort(-b)                     # loose (large b) -> tight
    b_o, sb_o, n_o = b[order], sb[order], np.asarray(n_obs, dtype=np.float64)[order]
    rel = sb_o / b_o
    z = rng.standard_normal((n_toys, 1))
    lam_cum = np.clip(b_o[None, :] * (1 + rel[None, :] * z), 0, None)
    lam_cum = np.minimum.accumulate(lam_cum, axis=1)      # nested: never increases towards tight WPs
    lam = lam_cum - np.concatenate([lam_cum[:, 1:], np.zeros((n_toys, 1))], axis=1)
    n_disj = rng.poisson(lam)
    n_cum = np.cumsum(n_disj[:, ::-1], axis=1)[:, ::-1]   # count above each WP threshold
    z_toys = z_discovery(n_cum, b_o[None, :], sb_o[None, :]).max(axis=1)
    t_obs = float(np.max(z_discovery(n_o, b_o, sb_o)))
    p = float((np.sum(z_toys >= t_obs) + 1) / (n_toys + 1))
    return p, float(p_to_z(p)), t_obs


# ---------------------------------------------------------------------------------------------------------
# Upper limits (step 13): one counting experiment, CLs with the test statistic n (Read 2002), the background
# uncertainty treated as in hybrid_pvalue (b' ~ Normal(b, sigma_b), clipped at 0), integrated by quadrature.
_Q_BAND = (st.norm.cdf(-2), st.norm.cdf(-1), 0.5, st.norm.cdf(1), st.norm.cdf(2))


def _b_nodes(b, sigma_b, n=64):
    if sigma_b <= 0:
        return np.array([max(float(b), 1e-9)]), np.array([1.0])
    x, w = np.polynomial.hermite_e.hermegauss(n)        # weight exp(-x^2 / 2)
    return np.clip(b + sigma_b * x, 1e-9, None), w / w.sum()


def cls_value(n_obs, s, b, sigma_b):
    """CLs = P(N <= n_obs | s + b) / P(N <= n_obs | b), marginalized over the background."""
    nodes, w = _b_nodes(b, sigma_b)
    return float(np.sum(w * st.poisson.cdf(n_obs, nodes + s)) / np.sum(w * st.poisson.cdf(n_obs, nodes)))


def cls_upper_limit(n_obs, b, sigma_b, cl=0.95):
    """Upper limit on the signal yield s at confidence level cl (CLs)."""
    f = lambda s: cls_value(n_obs, s, b, sigma_b) - (1 - cl)
    hi = max(3.0, n_obs + 5 * np.sqrt(n_obs + 1) + 5 * sigma_b + 5)
    while f(hi) > 0:
        hi *= 2
    return float(brentq(f, 0.0, hi, xtol=1e-7 * hi))


def background_n_quantiles(b, sigma_b, q=_Q_BAND):
    """Quantiles of the observed count under the background-only hypothesis (expected-limit bands:
    -2, -1, 0, +1, +2 standard deviations)."""
    nodes, w = _b_nodes(b, sigma_b)
    kmax = int(b + 10 * np.sqrt(b + 1) + 10 * sigma_b + 20)
    k = np.arange(kmax + 1)
    cdf = (w[:, None] * st.poisson.cdf(k[None, :], nodes[:, None])).sum(0)
    return [int(np.searchsorted(cdf, qq)) for qq in q]


def signed_z(n_obs, b, sigma_b):
    """Signed local significance of n_obs against b +- sigma_b (hybrid): Z > 0 from P(N >= n) for an excess,
    Z < 0 from P(N <= n) for a deficit; finite for n = 0."""
    nodes, w = _b_nodes(b, sigma_b)
    if n_obs >= np.sum(w * nodes):
        return float(st.norm.isf(np.sum(w * st.poisson.sf(n_obs - 1, nodes))))
    return float(-st.norm.isf(np.sum(w * st.poisson.cdf(n_obs, nodes))))
