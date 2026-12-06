"""Diagnostics: checking calibration where the theory cannot.

Two error terms of the analysis cannot be bounded from the reference images alone:

* the **real-distribution shift** ``gamma_shift`` between the reference images and the real
  images a deployed detector sees, and
* for Stouffer aggregation, the **dependence error** ``gamma_dep``.

Both enter the guarantee only through the probability that a real image falls in the
rejection region (the "level-specific" versions of these terms). That is a single number,
which can be checked directly on real images:

* :func:`fpr_summary` estimates the false positive rate on a sample of real images, with an
  exact Clopper-Pearson confidence interval;
* :func:`fpr_upper_bound` turns an observed count into a one-sided upper confidence bound,
  e.g. "at most 0.075 with 95% confidence";
* :func:`images_to_certify` gives how many real images from a deployment domain are needed to
  certify that the false positive rate there is at most ``(1 + slack) alpha``. For
  ``alpha = 0.05`` and ``slack = 0.5``, 304 images suffice if at most 5% of them are flagged.

For Stouffer aggregation, :func:`probit_correlation` estimates the average correlation
``rho_bar`` of the probit-transformed p-values, which predicts the type-I inflation through
:func:`realstats.guarantees.stouffer_fpr_under_correlation`.

On the real images released with RealStats, the false positive rate at ``alpha = 0.05`` of a
statistic calibrated on the reference mixture ranges from 0.016 to 0.27 across sources of
real images, whereas the ECDF error is about 0.006: checking the deployment domain matters
more than any other term.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm

__all__ = [
    "clopper_pearson",
    "fpr_upper_bound",
    "fpr_summary",
    "images_to_certify",
    "probit_correlation",
]


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Two-sided exact (Clopper-Pearson) confidence interval for a binomial proportion.

    >>> lo, hi = clopper_pearson(3231, 65028)
    >>> round(lo, 4), round(hi, 4)
    (0.048, 0.0514)
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    a = 1.0 - confidence
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def fpr_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided exact upper confidence bound for a false positive rate.

    If ``k`` of ``n`` real images are flagged, the true rate is at most the returned value with
    probability ``confidence`` (Clopper-Pearson).
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    if k == n:
        return 1.0
    return float(beta_dist.ppf(confidence, k + 1, n - k))


def fpr_summary(rejected, confidence: float = 0.95, alpha: Optional[float] = None) -> Dict[str, float]:
    """Summary of a false-positive-rate estimate on real images.

    Parameters
    ----------
    rejected : array-like of bool
        Decisions of the detector on real images (``True`` = flagged as fake).
    confidence : float
        Confidence level of the intervals.
    alpha : float, optional
        Nominal level, reported alongside for convenience.
    """
    r = np.asarray(rejected, dtype=bool).ravel()
    n, k = int(r.size), int(r.sum())
    if n == 0:
        raise ValueError("no images")
    lo, hi = clopper_pearson(k, n, confidence)
    out = {
        "n_images": n,
        "n_flagged": k,
        "fpr": k / n,
        "ci_low": lo,
        "ci_high": hi,
        "upper_bound_one_sided": fpr_upper_bound(k, n, confidence),
        "confidence": confidence,
    }
    if alpha is not None:
        out["alpha"] = alpha
    return out


def images_to_certify(
    alpha: float, slack: float = 0.5, confidence: float = 0.95, n_max: int = 10_000_000
) -> int:
    """Real images needed to certify a false positive rate of at most ``(1 + slack) alpha``.

    Returns the smallest ``n0`` such that, for *every* ``n >= n0``, observing at most a
    fraction ``alpha`` of flagged images among ``n`` real images from a domain gives a one-sided
    Clopper-Pearson upper bound of at most ``(1 + slack) alpha`` at the given confidence. (The
    condition is not monotone in ``n`` because counts are integers, hence "every".)

    >>> images_to_certify(0.05)
    304
    """
    target = (1.0 + slack) * alpha
    # Upper bound when the observed count is floor(alpha * n), the largest allowed.
    ns = np.arange(1, n_max + 1, dtype=np.int64)
    ks = np.floor(alpha * ns + 1e-12).astype(np.int64)
    # Fast coarse scan, then exact verification of the tail.
    last_fail = 0
    block = 200_000
    for start in range(0, n_max, block):
        n_blk = ns[start:start + block]
        k_blk = ks[start:start + block]
        ub = beta_dist.ppf(confidence, k_blk + 1, n_blk - k_blk)
        fails = np.flatnonzero(ub > target)
        if fails.size:
            last_fail = int(n_blk[fails[-1]])
        elif last_fail and start > 4 * last_fail:
            break
    if last_fail >= n_max:
        raise ValueError("no certificate within n_max images; increase slack or n_max")
    return last_fail + 1


def probit_correlation(pvalues, clip: float = 1e-6) -> Tuple[float, np.ndarray]:
    """Average pairwise correlation ``rho_bar`` of the probit-transformed p-values.

    Under the null, Stouffer's type-I error at level ``a`` is about
    ``Phi(Phi^{-1}(a) / sqrt(1 + (K - 1) rho_bar))`` (Proposition 2). Note that ``rho_bar``
    concerns the probit-transformed *two-sided p-values*, not the raw statistics: tail
    dependence can inflate Stouffer even when the raw statistics are uncorrelated.

    Returns
    -------
    rho_bar : float
        Mean of the off-diagonal correlations (NaN for a single statistic).
    corr : ndarray of shape (K, K)
        The correlation matrix.
    """
    P = np.asarray(pvalues, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError("expected an array of shape (n_images, K)")
    Z = norm.ppf(np.clip(P, clip, 1.0 - clip))
    K = Z.shape[1]
    if K < 2:
        return float("nan"), np.ones((1, 1))
    corr = np.corrcoef(Z, rowvar=False)
    off = corr[~np.eye(K, dtype=bool)]
    return float(np.nanmean(off)), corr
