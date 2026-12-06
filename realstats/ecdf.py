"""Empirical CDFs and empirical p-values.

The p-value of RealStats
------------------------
For a scalar statistic ``s`` with values ``S_1, ..., S_n`` on the real *reference* images,
RealStats uses the plug-in empirical CDF and the two-sided empirical p-value

    F_hat(t) = #{i : S_i <= t} / n,        p_hat(x) = 2 * min{ F_hat(s(x)), 1 - F_hat(s(x)) }.

The two-sided form does not presuppose whether fake images have larger or smaller values of
the statistic than real ones. With exact CDFs, ``p(X)`` is uniform on real images.

What v2 changes, and why
------------------------
* **Exact ECDF.** v1 evaluated F_hat on a histogram (``--cdf_bins``) and read off the value at
  the *right* edge of the bin that contains ``s``. Inside a bin this overstates F_hat, which
  makes left-tail p-values conservative but right-tail p-values anti-conservative, and the
  two tails are treated differently outside the reference range. The finite-sample
  guarantees hold for the exact ECDF, which costs one binary search per value.
  :class:`BinnedCDF` reproduces v1 exactly. (On the manifold-bias statistic released with
  RealStats, binning changes held-out error rates by at most 0.0002, but the error is not
  controlled in general.)
* **Ties.** The guarantees assume continuous statistics. Statistics stored in float32 do tie
  (121 of the 27,868 manifold-bias reference values released with RealStats are tied). With
  ``ties="randomize"`` (default) a test value equal to ``m`` reference values is ranked
  uniformly at random among the ``m + 1`` possible positions, exactly as an infinitesimal
  random jitter of all values would do.
* **Outside the reference range** both tails give ``p_hat = 0``: the image is more extreme
  than every reference image and is rejected at any level. This is the resolution limit
  behind the necessary reference-set size (Theorem 3 of the analysis): with ``n``
  reference images, minimum-p RealStats cannot certify type-I errors much below ``2K / n``.
* **NaN** statistics give NaN p-values (v1 silently mapped them to ``p_hat = 0``, "fake").
* ``kind="conformal"`` gives rank-based p-values ``(1 + count) / (n + 1)``. They never vanish
  and are valid on average over the reference set, but their two-sided version is at least
  ``2 / (n + 1)``, so minimum-p cannot reject at all unless ``n + 1 >= 2 / t_alpha``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .config import PVALUE_KINDS, TAILS, TIE_POLICIES

__all__ = ["EmpiricalCDF", "BinnedCDF", "two_sided_pvalues"]


def _check_choice(name: str, value: str, options: Tuple[str, ...]) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


class EmpiricalCDF:
    """Exact empirical CDF of one statistic on the real reference images.

    Parameters
    ----------
    reference_values : array-like of shape (n,)
        Values of the statistic on the ``n`` reference images. They must be finite: drop
        images whose statistic could not be computed before calibrating.
    name : str, optional
        Name of the statistic (used in messages and reports).

    Attributes
    ----------
    n : int
        Number of reference images.
    n_tied : int
        Number of reference values that equal an earlier one (0 for a continuous statistic).
    sorted_values : ndarray
        The reference values in increasing order.

    Examples
    --------
    >>> import numpy as np
    >>> cdf = EmpiricalCDF(np.arange(1.0, 11.0))      # reference values 1, 2, ..., 10
    >>> cdf.cdf([0.5, 3.0, 10.0])
    array([0. , 0.3, 1. ])
    >>> cdf.pvalues([0.5, 3.0, 5.5, 11.0], ties="plugin")
    array([0. , 0.6, 1. , 0. ])
    """

    def __init__(self, reference_values, name: Optional[str] = None):
        values = np.asarray(reference_values, dtype=np.float64).ravel()
        label = name or "statistic"
        if values.size < 2:
            raise ValueError(f"{label}: an empirical CDF needs at least two reference values")
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{label}: reference values contain NaN or infinite entries; "
                "remove these images before calibrating"
            )
        self.name = name
        self.sorted_values = np.sort(values)
        self.n = int(values.size)
        self.n_tied = int(self.n - np.unique(self.sorted_values).size)

    def __repr__(self) -> str:
        return f"EmpiricalCDF(name={self.name!r}, n={self.n}, n_tied={self.n_tied})"

    # ------------------------------------------------------------------ counting
    def counts(self, values) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(#{S_i < s}, #{S_i <= s})`` for each ``s`` in ``values``.

        NaN inputs give meaningless counts; :meth:`cdf` and :meth:`pvalues` mask them.
        """
        s = np.asarray(values, dtype=np.float64)
        below = np.searchsorted(self.sorted_values, s, side="left")
        at_or_below = np.searchsorted(self.sorted_values, s, side="right")
        return below, at_or_below

    def cdf(self, values) -> np.ndarray:
        """The plug-in ECDF ``F_hat(s) = #{S_i <= s} / n`` (NaN for NaN input)."""
        s = np.asarray(values, dtype=np.float64)
        _, at_or_below = self.counts(s)
        return np.where(np.isnan(s), np.nan, at_or_below / self.n)

    # ------------------------------------------------------------------ p-values
    def pvalues(
        self,
        values,
        *,
        tail: str = "two-sided",
        ties: str = "randomize",
        kind: str = "ecdf",
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Empirical p-values of ``values`` against the reference images.

        Parameters
        ----------
        values : array-like
            Statistic values of the images to test (any shape).
        tail : {"two-sided", "left", "right"}
            ``"left"`` gives ``F_hat(s)``, ``"right"`` gives ``1 - F_hat(s)`` and
            ``"two-sided"`` gives ``2 min{F_hat(s), 1 - F_hat(s)}``.
        ties : {"randomize", "conservative", "plugin"}
            Treatment of test values equal to reference values. ``"randomize"`` ranks the
            test value uniformly at random among the tied reference values (exact for
            continuous statistics, which have no ties); ``"conservative"`` counts tied values
            against rejection in both tails; ``"plugin"`` uses ``#{S_i <= s}`` for the left
            tail and ``#{S_i > s}`` for the right tail, the textbook formula used by v1.
        kind : {"ecdf", "conformal"}
            ``"ecdf"`` gives the plug-in p-value ``count / n`` analysed by the theory;
            ``"conformal"`` gives the rank-based ``(1 + count) / (n + 1)``.
        rng : numpy.random.Generator, optional
            Source of randomness for ``ties="randomize"``; only used when ties occur.

        Returns
        -------
        ndarray
            p-values in ``[0, 1]`` with the shape of ``values`` (NaN where ``values`` is NaN).
        """
        _check_choice("tail", tail, TAILS)
        _check_choice("ties", ties, TIE_POLICIES)
        _check_choice("kind", kind, PVALUE_KINDS)

        s = np.asarray(values, dtype=np.float64)
        nan = np.isnan(s)
        below, at_or_below = self.counts(s)
        n = self.n

        if ties == "randomize":
            n_equal = at_or_below - below
            if np.any((n_equal > 0) & ~nan):
                rng = np.random.default_rng() if rng is None else rng
                # Position of the test value among its tied reference values: 0, ..., n_equal.
                offset = np.floor(rng.random(s.shape) * (n_equal + 1)).astype(np.int64)
                left_count = below + np.minimum(offset, n_equal)
            else:
                left_count = at_or_below
            right_count = n - left_count
        elif ties == "conservative":
            left_count = at_or_below          # #{S_i <= s}
            right_count = n - below           # #{S_i >= s}
        else:  # "plugin"
            left_count = at_or_below          # #{S_i <= s}
            right_count = n - at_or_below     # #{S_i >  s}

        if kind == "ecdf":
            left_p = left_count / n
            right_p = right_count / n
        else:  # rank-based (conformal) p-values
            left_p = (1.0 + left_count) / (n + 1.0)
            right_p = (1.0 + right_count) / (n + 1.0)

        if tail == "left":
            p = left_p
        elif tail == "right":
            p = right_p
        else:
            p = np.minimum(1.0, 2.0 * np.minimum(left_p, right_p))
        return np.where(nan, np.nan, np.asarray(p, dtype=np.float64))


class BinnedCDF:
    """Histogram-based CDF of RealStats v1, kept to reproduce published numbers.

    v1 built ``np.histogram(values, bins, density=True)``, accumulated it into a CDF and, for
    a test value ``s`` in bin ``b``, used the cumulative mass up to the *right* edge of ``b``.
    Values below the first edge used the first bin, values above the last edge the last bin.
    Prefer :class:`EmpiricalCDF`; see the module docstring for the differences.

    Parameters
    ----------
    reference_values : array-like of shape (n,)
        Reference values of the statistic.
    bins : int
        Number of histogram bins (v1: ``--cdf_bins``).
    name : str, optional
        Name of the statistic.
    """

    def __init__(self, reference_values, bins: int = 500, name: Optional[str] = None):
        values = np.asarray(reference_values).ravel()
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name or 'statistic'}: reference values contain NaN or infinite entries")
        hist, edges = np.histogram(values, bins=bins, density=True)
        self.name = name
        self.n = int(values.size)
        self.n_tied = int(self.n - np.unique(values).size)
        self.edges = edges
        self.cdf_values = np.cumsum(hist) * np.diff(edges)

    def __repr__(self) -> str:
        return f"BinnedCDF(name={self.name!r}, n={self.n}, bins={len(self.cdf_values)})"

    def cdf(self, values) -> np.ndarray:
        """The binned CDF value used by v1 (NaN for NaN input)."""
        s = np.asarray(values)
        index = np.clip(np.digitize(s, self.edges) - 1, 0, len(self.cdf_values) - 1)
        return np.where(np.isnan(np.asarray(s, dtype=np.float64)), np.nan, self.cdf_values[index])

    def pvalues(self, values, *, tail: str = "two-sided", **_ignored) -> np.ndarray:
        """v1 p-values (clipped to ``[0, 1]`` as in v1); NaN for NaN input."""
        _check_choice("tail", tail, TAILS)
        left = self.cdf(values)
        if tail == "left":
            p = left
        elif tail == "right":
            p = 1.0 - left
        else:
            p = np.minimum(left, 1.0 - left) * 2.0
        return np.clip(p, 0.0, 1.0)


def two_sided_pvalues(reference_values, test_values, *, ties: str = "randomize", rng=None) -> np.ndarray:
    """Two-sided empirical p-values of ``test_values`` against ``reference_values``.

    A convenience wrapper around ``EmpiricalCDF(reference_values).pvalues(test_values)``.

    >>> two_sided_pvalues([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 5.0], ties="plugin")
    array([0., 1., 0.])
    """
    return EmpiricalCDF(reference_values).pvalues(test_values, ties=ties, rng=rng)
