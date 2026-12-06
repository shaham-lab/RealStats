"""Finite-sample guarantees and reference-set sizes for RealStats.

These functions evaluate the bounds of the finite-sample analysis of RealStats. Notation:

    n      number of real reference (calibration) images on which the ECDFs are computed
    K      number of selected statistics
    M      number of candidate statistics (when the selection reused the reference images)
    alpha  significance level;  alpha_bar = -log(1 - alpha) = alpha + O(alpha^2)
    delta  the guarantee holds with probability at least 1 - delta over the reference images

Theorem 1 (any L-Lipschitz aggregation rule, uniform ECDF control):
    FPR <= alpha + 2 L eps_n + gamma_dep + gamma_shift,   eps_n = sqrt(log(2K / delta) / (2n)).
    For minimum-p, L = K, so a type-I excess eta needs n >= 2 K^2 log(2K / delta) / eta^2,
    quadratic in K / alpha when eta is proportional to alpha.

Theorem 2 (minimum-p, tail-sensitive analysis, *any* dependence among the statistics):
    FPR <= alpha_bar + K rho_n + gamma_shift,
    rho_n = 2 sqrt(t_alpha L_delta / n) + 4 L_delta / n,  L_delta = log(4K / delta),
    and power >= P_Q{ min_j p_j(X) < t_alpha - 2 sqrt(t_alpha L_delta / n) }.
    The required n grows linearly in K / alpha.

Theorem 3 (necessary size, independent statistics, no shift):
    if P_D{FPR(D) <= r} >= 1 - delta with delta <= 1/2, then
    n >= g_{1-delta} / log(1 / (1 - r)) > (2K - 1/3) (1 - r) / r,
    where g_{1-delta} is the (1 - delta)-quantile of Gamma(2K, 1).

Proposition 2 (Stouffer under correlation): if the probit-transformed p-values are jointly
    Gaussian with average pairwise correlation rho_bar, Stouffer's type-I error at level a is
    Phi(Phi^{-1}(a) / sigma), sigma^2 = 1 + (K - 1) rho_bar.

``gamma_shift`` (shift between calibration-time and deployment real images) and
``gamma_dep`` (dependence) are not estimable from the reference images alone; the bounds
below report the remaining terms, and :mod:`realstats.diagnostics` provides the checks.

All numbers in the paper's Table 1 and Section 5 are reproduced by ``tests/test_guarantees.py``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

from .aggregation import minp_threshold

__all__ = [
    "alpha_bar",
    "dkw_epsilon",
    "theorem1_fpr_bound",
    "theorem1_required_n",
    "log_term",
    "rho_n",
    "theorem2_fpr_bound",
    "theorem2_required_n",
    "theorem2_power_threshold",
    "theorem3_necessary_n",
    "stouffer_fpr_under_correlation",
    "simulate_minp_fpr_quantile",
]


def alpha_bar(alpha: float) -> float:
    """``-log(1 - alpha)``: the type-I cap of minimum-p under arbitrary dependence.

    >>> round(alpha_bar(0.05), 4)
    0.0513
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(-math.log1p(-alpha))


# ---------------------------------------------------------------------- Theorem 1
def dkw_epsilon(n: int, K: int, delta: float) -> float:
    """``eps_n = sqrt(log(2K / delta) / (2n))``: uniform ECDF accuracy of K statistics (DKW)."""
    _check(n=n, K=K, delta=delta)
    return math.sqrt(math.log(2 * K / delta) / (2 * n))


def theorem1_fpr_bound(
    n: int,
    K: int,
    alpha: float,
    delta: float,
    L: Optional[float] = None,
    union_size: Optional[int] = None,
    gamma_dep: float = 0.0,
    gamma_shift: float = 0.0,
) -> float:
    """Type-I bound of Theorem 1: ``alpha + 2 L eps_n + gamma_dep + gamma_shift``.

    Parameters
    ----------
    L : float, optional
        Lipschitz constant of the aggregation rule in the sup norm (default ``K``,
        the constant of minimum-p).
    union_size : int, optional
        Number of statistics in the union bound defining ``eps_n`` (default ``K``; use the
        number of candidates ``M`` if the statistics were selected on the reference images).
    """
    L = K if L is None else L
    eps = dkw_epsilon(n, union_size or K, delta)
    return alpha + 2.0 * L * eps + gamma_dep + gamma_shift


def theorem1_required_n(K: int, delta: float, eta: float, L: Optional[float] = None) -> int:
    """Smallest ``n`` with ``2 L eps_n <= eta``: ``ceil(2 L^2 log(2K / delta) / eta^2)``.

    >>> theorem1_required_n(K=5, delta=0.05, eta=0.025)   # Table 1, K = 5
    423866
    """
    L = K if L is None else L
    return int(math.ceil(2.0 * L * L * math.log(2 * K / delta) / (eta * eta) - 1e-9))


# ---------------------------------------------------------------------- Theorem 2
def log_term(K: int, delta: float, M: Optional[int] = None) -> float:
    """``L_delta = log(4K / delta)``, or ``log(4 M^2 / delta)`` if the ``K`` statistics were
    selected from ``M`` candidates on the reference images themselves (a union bound over all
    candidates and all possible thresholds)."""
    _check(K=K, delta=delta)
    if M is None:
        return math.log(4 * K / delta)
    if M < K:
        raise ValueError("the number of candidates M must be at least K")
    return math.log(4 * M * M / delta)


def _threshold(alpha: float, K: int, correction: str) -> float:
    if correction == "sidak":
        return minp_threshold(alpha, K)
    if correction == "bonferroni":
        return alpha / K
    raise ValueError("correction must be 'sidak' or 'bonferroni'")


def rho_n(n: int, K: int, alpha: float, delta: float, M: Optional[int] = None, correction: str = "sidak") -> float:
    """Per-statistic ECDF error of Theorem 2: ``2 sqrt(t L_delta / n) + 4 L_delta / n``.

    ``t`` is the per-statistic threshold, ``1 - (1 - alpha)^(1/K)`` (Sidak) or ``alpha / K``
    (Bonferroni).
    """
    _check(n=n, K=K, delta=delta)
    t = _threshold(alpha, K, correction)
    L = log_term(K, delta, M)
    return 2.0 * math.sqrt(t * L / n) + 4.0 * L / n


def theorem2_fpr_bound(
    n: int,
    K: int,
    alpha: float,
    delta: float,
    M: Optional[int] = None,
    correction: str = "sidak",
    gamma_shift: float = 0.0,
) -> float:
    """Type-I bound of Theorem 2 for minimum-p, valid under any dependence.

    Returns ``alpha_bar + K rho_n + gamma_shift`` for the Sidak-corrected minimum-p rule
    (``correction="sidak"``, the RealStats default) and ``alpha + K rho_n + gamma_shift`` for
    the Bonferroni rule. The bound holds with probability at least ``1 - delta`` over the
    reference images.

    >>> round(theorem2_fpr_bound(n=27868, K=4, alpha=0.05, delta=0.05, M=12), 3)
    0.073
    """
    base = alpha_bar(alpha) if correction == "sidak" else alpha
    return base + K * rho_n(n, K, alpha, delta, M=M, correction=correction) + gamma_shift


def theorem2_required_n(
    K: int, alpha: float, delta: float, eta: float, M: Optional[int] = None, correction: str = "sidak"
) -> int:
    """Smallest ``n`` with ``K rho_n <= eta`` (an ECDF-induced type-I excess of at most ``eta``).

    Uses the exact solution of the quadratic inequality ``4 x^2 + 2 sqrt(K t) x <= eta`` in
    ``x = sqrt(K L_delta / n)``, i.e. ``n >= K L_delta (sqrt(Kt + 4 eta) + sqrt(Kt))^2 / eta^2``
    with ``Kt <= alpha_bar``. (The paper states the simpler sufficient condition
    ``n >= max{16 K alpha_bar L_delta / eta^2, 8 K L_delta / eta}``.)

    >>> theorem2_required_n(K=5, alpha=0.05, delta=0.05, eta=0.025)   # Table 1, K = 5
    18156
    """
    if eta <= 0:
        raise ValueError("eta must be positive")
    L = log_term(K, delta, M)
    a = alpha_bar(alpha) if correction == "sidak" else alpha  # upper bound on K t
    n = K * L * (math.sqrt(a + 4 * eta) + math.sqrt(a)) ** 2 / (eta * eta)
    return int(math.ceil(n - 1e-9))


def theorem2_power_threshold(n: int, K: int, alpha: float, delta: float, M: Optional[int] = None) -> float:
    """``tau = t_alpha - 2 sqrt(t_alpha L_delta / n)``: fakes with ``min_j p_j(X) < tau`` (oracle
    p-values) are detected with probability at least ``1 - delta`` over the reference set.
    Close to the oracle threshold ``t_alpha`` once ``n >> K L_delta / alpha``."""
    t = minp_threshold(alpha, K)
    return t - 2.0 * math.sqrt(t * log_term(K, delta, M) / n)


# ---------------------------------------------------------------------- Theorem 3
def theorem3_necessary_n(K: int, r: float, delta: float) -> int:
    """Smallest reference-set size compatible with ``P_D{FPR(D) <= r} >= 1 - delta``.

    Valid for minimum-p with plug-in ECDF p-values, independent statistics and no shift, and
    ``delta <= 1/2``: ``n >= g_{1-delta} / log(1 / (1 - r))``, with ``g_{1-delta}`` the
    ``(1 - delta)``-quantile of Gamma(2K, 1). An image outside the range of the reference
    values gets ``p_hat = 0`` and is always rejected, and these ``2K`` regions carry real
    mass of about ``2K / n``.

    >>> theorem3_necessary_n(K=5, r=alpha_bar(0.05) + 0.025, delta=0.05)   # Table 1, K = 5
    198
    """
    if not 0.0 < r < 1.0:
        raise ValueError("r must lie in (0, 1)")
    if not 0.0 < delta <= 0.5:
        raise ValueError("Theorem 3 requires 0 < delta <= 1/2")
    g = gamma_dist.ppf(1.0 - delta, 2 * K)
    return int(math.ceil(g / -math.log1p(-r) - 1e-9))


# ---------------------------------------------------------------------- Proposition 2
def stouffer_fpr_under_correlation(alpha: float, K: int, rho_bar: float) -> float:
    """Type-I error of (unclipped) Stouffer aggregation at level ``alpha`` when the probit-
    transformed p-values are jointly Gaussian with average pairwise correlation ``rho_bar``.

    >>> [round(stouffer_fpr_under_correlation(0.05, 10, r), 3) for r in (0.02, 0.05, 0.1)]
    [0.065, 0.086, 0.116]
    """
    if K < 1:
        raise ValueError("K must be at least 1")
    var = 1.0 + (K - 1) * rho_bar
    if var <= 0:
        raise ValueError("rho_bar must exceed -1 / (K - 1)")
    return float(norm.cdf(norm.ppf(alpha) / math.sqrt(var)))


# ---------------------------------------------------------------------- simulation
def simulate_minp_fpr_quantile(
    n: int, K: int, alpha: float, quantile: float = 0.95, n_sims: int = 200_000, seed: int = 0
) -> float:
    """Quantile over reference sets of the type-I error of minimum-p, for independent statistics.

    Uses the exact law of the conditional rejection probability of one statistic: with
    ``m = floor(n t_alpha / 2)``, statistic ``j`` rejects a fresh real image with probability
    ``W_j ~ Beta(2m + 2, n - 2m - 1)`` given the reference set, and the conditional type-I error
    of minimum-p is ``1 - prod_j (1 - W_j)``. Fast enough for ``n`` in the millions.
    """
    t = minp_threshold(alpha, K)
    m = int(math.floor(n * t / 2.0))
    if 2 * m + 1 >= n:
        return 1.0
    rng = np.random.default_rng(seed)
    W = beta_dist.rvs(2 * m + 2, n - 2 * m - 1, size=(n_sims, K), random_state=rng)
    fpr = 1.0 - np.prod(1.0 - W, axis=1)
    return float(np.quantile(fpr, quantile))


def _check(n: Optional[int] = None, K: Optional[int] = None, delta: Optional[float] = None) -> None:
    if n is not None and n < 1:
        raise ValueError("n must be positive")
    if K is not None and K < 1:
        raise ValueError("K must be positive")
    if delta is not None and not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
