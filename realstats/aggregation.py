"""Aggregation of the selected p-values into one RealStats score.

For an image with selected p-values ``p_1, ..., p_K``, RealStats reports a single score
``P`` and declares the image fake when ``P <= alpha``.

Minimum-p (Sidak-Tippett), the default
    ``P = 1 - (1 - min_j p_j)^K``. Rejects iff ``min_j p_j <= t_alpha = 1 - (1 - alpha)^(1/K)``,
    which is about ``alpha / K``. Exactly uniform for independent uniform inputs; under
    *arbitrary* dependence its type-I error is at most ``-log(1 - alpha) = alpha + O(alpha^2)``
    (a union bound), and its finite-sample guarantee needs a reference set that grows only
    linearly in ``K / alpha`` (Theorem 2 of the analysis). Powerful when a fake image is
    extreme under at least one statistic.

Bonferroni
    ``P = min{1, K min_j p_j}``. Rejects iff ``min_j p_j <= alpha / K``; its type-I error is
    at most ``alpha`` under arbitrary dependence (no ``alpha^2`` term), at the price of a
    marginally smaller per-statistic threshold.

Stouffer
    ``P = Phi(K^{-1/2} sum_j Phi^{-1}(clip_c(p_j)))``, ``clip_c(u) = min{max{u, c}, 1 - c}``.
    Accumulates weak evidence spread over many statistics, so it can be more powerful than
    minimum-p, but positive correlation among the probit-transformed p-values inflates its
    type-I error: with ``K = 10`` and ``alpha = 0.05``, an average correlation of 0.05 already
    gives 0.086 (Proposition 2). Clipping is needed because empirical p-values can be 0 or 1;
    for independent statistics it costs at most ``2 K c`` of calibration (Proposition 1).

All functions take an array of shape ``(N, K)`` (one row per image) and propagate NaN.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import combine_pvalues, norm

from .config import FLOAT32_EPS

__all__ = [
    "aggregate",
    "minp_threshold",
    "bonferroni_threshold",
    "stouffer_z",
    "reject",
    "aggregate_v1",
]


def _as_matrix(pvalues) -> np.ndarray:
    P = np.asarray(pvalues, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    if P.ndim != 2 or P.shape[1] == 0:
        raise ValueError(f"expected p-values of shape (n_images, K) with K >= 1, got {P.shape}")
    finite = P[~np.isnan(P)]
    if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
        raise ValueError("p-values must lie in [0, 1]")
    return P


def minp_threshold(alpha: float, K: int) -> float:
    """Per-statistic threshold of minimum-p: ``t_alpha = 1 - (1 - alpha)^(1/K)``.

    Computed as ``-expm1(log1p(-alpha) / K)`` to stay accurate for small ``alpha``.
    ``alpha / K <= t_alpha <= -log(1 - alpha) / K``.

    >>> round(minp_threshold(0.05, 4), 6)
    0.012741
    """
    if not 0.0 < alpha < 1.0 or K < 1:
        raise ValueError("need 0 < alpha < 1 and K >= 1")
    return float(-np.expm1(np.log1p(-alpha) / K))


def bonferroni_threshold(alpha: float, K: int) -> float:
    """Per-statistic threshold of the Bonferroni rule, ``alpha / K``."""
    if not 0.0 < alpha < 1.0 or K < 1:
        raise ValueError("need 0 < alpha < 1 and K >= 1")
    return alpha / K


def stouffer_z(pvalues, clip: float) -> np.ndarray:
    """Stouffer's statistic ``K^{-1/2} sum_j Phi^{-1}(clip_c(p_j))`` (small = evidence of fake)."""
    if not 0.0 < clip < 0.5:
        raise ValueError(f"the Stouffer clipping level must lie in (0, 1/2), got {clip}")
    P = _as_matrix(pvalues)
    z = norm.ppf(np.clip(P, clip, 1.0 - clip))
    return z.sum(axis=1) / np.sqrt(P.shape[1])


def aggregate(pvalues, method: str = "minp", *, stouffer_clip: float | None = None) -> np.ndarray:
    """Aggregate per-statistic p-values into one score per image.

    Parameters
    ----------
    pvalues : array-like of shape (N, K) or (N,)
        Selected p-values, one row per image.
    method : {"minp", "bonferroni", "stouffer", "v1-minp", "v1-stouffer", "v1-manual-stouffer"}
        Aggregation rule; the ``"v1-*"`` names are exact replicas of the v1 implementations.
    stouffer_clip : float, optional
        Clipping level ``c`` in ``(0, 1/2)``; required for ``"stouffer"``.

    Returns
    -------
    ndarray of shape (N,)
        Aggregated scores in ``[0, 1]``; NaN where any input of the row is NaN.

    Examples
    --------
    >>> import numpy as np
    >>> P = np.array([[0.01, 0.5, 0.9], [0.4, 0.6, 0.2]])
    >>> np.round(aggregate(P, "minp"), 4)
    array([0.0297, 0.488 ])
    >>> np.round(aggregate(P, "bonferroni"), 4)
    array([0.03, 0.6 ])
    """
    if method.startswith("v1-"):
        return aggregate_v1(pvalues, method[3:])
    P = _as_matrix(pvalues)
    K = P.shape[1]
    if method == "minp":
        m = P.min(axis=1)  # NaN propagates
        with np.errstate(divide="ignore"):
            out = -np.expm1(K * np.log1p(-m))  # = 1 - (1 - m)^K, accurate for small m
        return out + 0.0  # turn -0.0 into 0.0
    if method == "bonferroni":
        return np.minimum(1.0, K * P.min(axis=1))
    if method == "stouffer":
        if stouffer_clip is None:
            raise ValueError("Stouffer aggregation needs a clipping level stouffer_clip in (0, 1/2)")
        return norm.cdf(stouffer_z(P, stouffer_clip))
    raise ValueError(f"unknown aggregation method {method!r}")


def reject(scores, alpha: float, rule: str = "le") -> np.ndarray:
    """Decision ``score <= alpha`` (``rule="le"``, as analysed) or ``score < alpha`` (v1).

    NaN scores are never rejected.
    """
    s = np.asarray(scores, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if rule == "le":
            out = s <= alpha
        elif rule == "lt":
            out = s < alpha
        else:
            raise ValueError(f"rule must be 'le' or 'lt', got {rule!r}")
    return out & ~np.isnan(s)


def aggregate_v1(pvalues, ensemble_test: str) -> np.ndarray:
    """Exact replica of ``utils.perform_ensemble_testing`` of RealStats v1 (scores only).

    ``"minp"`` and ``"manual-stouffer"`` clip p-values to ``[eps, 1 - eps]`` with
    ``eps = float32 machine epsilon``; ``"stouffer"`` calls
    ``scipy.stats.combine_pvalues(method="stouffer")`` without clipping, which returns NaN
    for an image with one p-value equal to 0 and another equal to 1.
    """
    P = _as_matrix(pvalues)
    if ensemble_test == "stouffer":
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for row in P:
                out.append(combine_pvalues(row, method="stouffer")[1])
        return np.asarray(out, dtype=np.float64)
    if ensemble_test == "manual-stouffer":
        Pc = np.clip(P, FLOAT32_EPS, 1.0 - FLOAT32_EPS)
        return norm.cdf(norm.ppf(Pc).sum(axis=1) / np.sqrt(Pc.shape[1]))
    if ensemble_test == "minp":
        Pc = np.clip(P, FLOAT32_EPS, 1.0 - FLOAT32_EPS)
        return 1.0 - (1.0 - Pc.min(axis=1)) ** Pc.shape[1]
    raise ValueError(f"invalid v1 ensemble test {ensemble_test!r}")
