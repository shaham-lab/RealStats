"""Selecting the statistics: sample splitting, dependence screening and calibration checks.

RealStats computes ``M`` candidate statistics and keeps a group of ``K`` of them that are
approximately independent on real images and whose aggregate score looks calibrated.
This module implements that stage.

1. **Sample splitting** (:func:`split_reference`). The finite-sample guarantees assume that
   the reference images on which the ECDFs are computed are independent of the images used
   to *select* the statistics. v2 therefore selects on a random part of the reference
   images and computes the ECDFs on the rest. The split is a deterministic function of the
   image identifiers (paths) and a seed, so it can be recomputed at inference time.

2. **Dependence screening** (:func:`dependence_matrix`). For every pair of candidates, the
   association between their two-sided *p-values* is measured by Cramer's V of a
   ``bins x bins`` contingency table. Screening p-values rather than raw statistics matters:
   Stouffer is inflated by correlation of the probit-transformed p-values, which can be
   present even when the raw statistics are uncorrelated (tail dependence). v2 uses the
   bias-corrected V (Bergsma, 2013): under independence the uncorrected V is about
   ``sqrt((bins - 1) / n)``, so on a few thousand selection images it alone exceeds the usual
   thresholds, while the corrected V stays near 0. Pairs whose V cannot be computed are
   treated as dependent (v1 treated them as independent).

3. **Candidate groups** (:func:`maximal_cliques`). Statistics are nodes of a graph with an
   edge between every approximately independent pair; candidate groups are its maximal
   cliques, including single statistics (v1 discarded isolated nodes and failed when no
   pair was independent).

4. **Calibration check** (:func:`level_check`). The quantity that matters is the excess
   rejection rate of the aggregate score at the level actually used,
   ``P{A(p(X)) <= alpha} - alpha`` (the dependence error at ``alpha``). v2 keeps a group only if
   the rejection rate of its aggregate on the selection images is not significantly above
   ``alpha`` (one-sided exact binomial test on all selection images). v1 instead required
   the p-value of a KS uniformity test on 1,000 subsampled scores to lie in
   ``0.5 +/- threshold``, which has little power in the tail and also rejects groups that look
   *too* uniform (:func:`ks_check_v1`).

   For minimum-p, the check essentially always passes, as it should: the type-I error of
   minimum-p is at most ``-log(1 - alpha)`` under any dependence. It matters for Stouffer.

5. **Choice** (:func:`select_statistics`). Among the groups that pass, prefer the one that
   contains the most preferred statistics, then the largest, then the least dependent.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import networkx as nx
import numpy as np
from scipy.stats import binom, chi2_contingency, kstest

from .aggregation import aggregate, reject
from .diagnostics import probit_correlation

__all__ = [
    "Split",
    "SelectionError",
    "SelectionResult",
    "stable_unit_hash",
    "split_reference",
    "cramers_v",
    "dependence_matrix",
    "spearman_matrix",
    "independence_graph",
    "maximal_cliques",
    "level_check",
    "ks_check_v1",
    "select_statistics",
]


class SelectionError(RuntimeError):
    """Raised when no group of statistics passes the calibration check."""


# ---------------------------------------------------------------------- splitting
@dataclass(frozen=True)
class Split:
    """Indices of the reference images used for selection and for calibration (ECDFs)."""

    selection: np.ndarray
    calibration: np.ndarray

    @property
    def n_selection(self) -> int:
        return int(self.selection.size)

    @property
    def n_calibration(self) -> int:
        return int(self.calibration.size)


def stable_unit_hash(key: str, seed: int = 0) -> float:
    """Map ``(seed, key)`` to a number in ``[0, 1)`` with SHA-256 (stable across runs and machines)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


def split_reference(
    n: Optional[int] = None,
    image_ids: Optional[Sequence[str]] = None,
    fraction: float = 0.3,
    seed: int = 0,
) -> Split:
    """Split the reference images into a selection part and a calibration part.

    Parameters
    ----------
    n : int, optional
        Number of reference images (used when ``image_ids`` is not given).
    image_ids : sequence of str, optional
        Identifiers of the reference images, typically their paths. When given, image ``i``
        goes to the selection part iff ``stable_unit_hash(image_ids[i], seed) < fraction``, so
        the split of an image does not depend on the other images or on their order, and
        ``inference.py`` can recompute it.
    fraction : float
        Expected fraction of images used for selection.
    seed : int
        Seed of the split.

    Returns
    -------
    Split
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")
    if image_ids is not None:
        u = np.fromiter((stable_unit_hash(str(i), seed) for i in image_ids), dtype=np.float64)
        selection = np.flatnonzero(u < fraction)
        calibration = np.flatnonzero(u >= fraction)
    else:
        if n is None:
            raise ValueError("give either n or image_ids")
        perm = np.random.default_rng(seed).permutation(n)
        k = int(round(fraction * n))
        selection, calibration = np.sort(perm[:k]), np.sort(perm[k:])
    if selection.size < 2 or calibration.size < 2:
        raise ValueError(
            f"the split leaves {selection.size} selection and {calibration.size} calibration images; "
            "need at least 2 of each"
        )
    return Split(selection=selection, calibration=calibration)


# ---------------------------------------------------------------------- dependence
def cramers_v(x, y, bins: int = 15, bias_correction: bool = True) -> float:
    """Cramer's V between two p-value vectors.

    The p-values are binned on ``[0, 1]`` into a ``bins x bins`` contingency table; empty rows
    and columns are dropped before the chi-square statistic is computed.

    Parameters
    ----------
    x, y : array-like of shape (n,)
        p-values of two statistics on the same images.
    bins : int
        Bins per axis.
    bias_correction : bool
        Use the bias-corrected estimator of Bergsma (2013). Under independence the
        uncorrected V is about ``sqrt((bins - 1) / n)``, which grows as ``n`` shrinks (0.083
        with 15 bins and n = 2,000, above the usual thresholds of 0.05-0.07), whereas the
        corrected V stays near 0 (mean 0.009, 95% quantile 0.03 at n = 2,000; mean 0.005 at
        n = 8,000).

    Returns
    -------
    float
        V in ``[0, 1]``, or NaN if the table is degenerate (fewer than two non-empty rows or
        columns), in which case the pair should be treated as dependent.
    """
    table, _, _ = np.histogram2d(x, y, bins=(bins, bins), range=[[0.0, 1.0], [0.0, 1.0]])
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    r, k = table.shape
    if r < 2 or k < 2:
        return float("nan")
    n = table.sum()
    chi2 = chi2_contingency(table, correction=False)[0]
    phi2 = chi2 / n
    if not bias_correction:
        return float(np.sqrt(phi2 / (min(r, k) - 1)))
    phi2_c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_c = r - (r - 1) ** 2 / (n - 1)
    k_c = k - (k - 1) ** 2 / (n - 1)
    denom = min(r_c - 1, k_c - 1)
    return float(np.sqrt(phi2_c / denom)) if denom > 0 else float("nan")


def dependence_matrix(pvalues, bins: int = 15, bias_correction: bool = True) -> np.ndarray:
    """Pairwise Cramer's V of the columns of ``pvalues`` (shape ``(n_images, M)``).

    Returns a symmetric ``(M, M)`` matrix with zeros on the diagonal.
    """
    P = np.asarray(pvalues, dtype=np.float64)
    M = P.shape[1]
    V = np.zeros((M, M))
    for i in range(M):
        for j in range(i):
            V[i, j] = V[j, i] = cramers_v(P[:, i], P[:, j], bins=bins, bias_correction=bias_correction)
    return V


def spearman_matrix(values) -> np.ndarray:
    """Spearman rank correlation matrix of the columns of ``values`` (for reporting)."""
    X = np.asarray(values, dtype=np.float64)
    ranks = np.argsort(np.argsort(X, axis=0, kind="stable"), axis=0, kind="stable").astype(np.float64)
    if X.shape[1] == 1:
        return np.ones((1, 1))
    return np.corrcoef(ranks, rowvar=False)


def independence_graph(keys: Sequence[str], V: np.ndarray, threshold: float) -> nx.Graph:
    """Graph on ``keys`` with an edge between every pair whose Cramer's V is below ``threshold``.

    NaN entries (dependence could not be measured) give no edge.
    """
    G = nx.Graph()
    G.add_nodes_from(keys)
    M = len(keys)
    for i in range(M):
        for j in range(i):
            v = V[i, j]
            if np.isfinite(v) and v < threshold:
                G.add_edge(keys[i], keys[j])
    return G


def maximal_cliques(G: nx.Graph, order: Optional[Sequence[str]] = None) -> List[List[str]]:
    """All maximal cliques of ``G`` (single statistics included), in a deterministic order.

    Members of each clique follow ``order`` (default: node insertion order); cliques are
    sorted by decreasing size, then by the positions of their members.
    """
    order = list(order) if order is not None else list(G.nodes)
    position = {key: i for i, key in enumerate(order)}
    cliques = [sorted(c, key=position.__getitem__) for c in nx.find_cliques(G)]
    cliques.sort(key=lambda c: (-len(c), [position[k] for k in c]))
    return cliques


# ---------------------------------------------------------------------- calibration checks
def level_check(scores, alpha: float, significance: float = 0.05, rule: str = "le") -> Dict[str, float]:
    """One-sided exact binomial test that the rejection rate at ``alpha`` is not above ``alpha``.

    Parameters
    ----------
    scores : array-like
        Aggregate scores of real (selection) images.
    alpha : float
        Level at which the detector will be used.
    significance : float
        The check fails if ``P(Bin(m, alpha) >= k) < significance``, where ``k`` of the ``m``
        images are rejected.
    rule : {"le", "lt"}
        Decision rule (see :func:`realstats.aggregation.reject`).

    Returns
    -------
    dict
        ``rate``, ``n_rejected``, ``n_images``, ``binomial_pvalue`` and ``passed``.
    """
    s = np.asarray(scores, dtype=np.float64)
    s = s[~np.isnan(s)]
    m = int(s.size)
    if m == 0:
        raise ValueError("no finite scores")
    k = int(reject(s, alpha, rule).sum())
    p = float(binom.sf(k - 1, m, alpha))  # P(Bin(m, alpha) >= k)
    return {
        "check": "level",
        "alpha": alpha,
        "rate": k / m,
        "n_rejected": k,
        "n_images": m,
        "binomial_pvalue": p,
        "passed": bool(p >= significance),
    }


def ks_check_v1(scores, abs_threshold: float = 0.45, subsample: int = 1000) -> Dict[str, float]:
    """The v1 uniformity check: KS test on ``subsample`` scores drawn with ``np.random.choice``.

    The group passes iff ``|KS p-value - 0.5| <= abs_threshold``. Uses NumPy's global random
    state, as v1 did, so that seeded v1 runs are reproduced.
    """
    s = np.asarray(scores, dtype=np.float64)
    sub = np.random.choice(s, size=subsample, replace=False)
    _, p = kstest(sub, "uniform", args=(0, 1))
    return {"check": "ks", "ks_pvalue": float(p), "passed": bool(abs(p - 0.5) <= abs_threshold)}


# ---------------------------------------------------------------------- selection
@dataclass
class SelectionResult:
    """Outcome of :func:`select_statistics`."""

    selected: List[str]
    candidates: List[Dict]
    keys: List[str]
    cramers_v: np.ndarray
    n_images: int
    rho_bar: float = float("nan")
    notes: List[str] = field(default_factory=list)

    def summary(self, top: int = 5) -> Dict:
        """A JSON-friendly summary (the ``top`` best candidate groups)."""
        ranked = sorted(self.candidates, key=lambda c: c["rank_key"], reverse=True)
        return {
            "selected": list(self.selected),
            "n_candidates_statistics": len(self.keys),
            "n_groups": len(self.candidates),
            "n_groups_passed": sum(c["passed"] for c in self.candidates),
            "n_selection_images": self.n_images,
            "rho_bar_probit": self.rho_bar,
            "top_groups": [
                {k: v for k, v in c.items() if k not in ("rank_key",)} for c in ranked[:top]
            ],
            "notes": list(self.notes),
        }


def _matched_preferred(group: Iterable[str], preferred: Sequence[str]) -> List[str]:
    tokens = {str(p).strip().lower() for p in preferred if p is not None and str(p).strip()}
    return sorted(t for t in tokens if any(t in key.lower() for key in group))


def select_statistics(
    pvalues,
    keys: Sequence[str],
    *,
    alpha: float = 0.05,
    aggregation: str = "minp",
    stouffer_clip: Optional[float] = None,
    dependence_bins: int = 15,
    cramers_v_threshold: float = 0.07,
    bias_correction: bool = True,
    calibration_check: str = "level",
    check_significance: float = 0.05,
    ks_pvalue_abs_threshold: float = 0.45,
    ks_subsample: int = 1000,
    preferred_statistics: Sequence[str] = (),
    rule: str = "le",
    v1_dependence: bool = False,
) -> SelectionResult:
    """Choose a group of approximately independent, calibrated statistics.

    Parameters
    ----------
    pvalues : array-like of shape (n_images, M)
        Two-sided p-values of the ``M`` candidate statistics on the *selection* images.
    keys : sequence of str
        Names of the ``M`` candidates (columns of ``pvalues``).
    alpha : float
        Level at which the detector will be used (for the level check).
    aggregation, stouffer_clip :
        Aggregation rule whose calibration is checked (see :func:`realstats.aggregate`).
    dependence_bins, cramers_v_threshold, bias_correction :
        Dependence screening (see :func:`cramers_v`).
    calibration_check : {"level", "ks", "none"}
        See :func:`level_check` and :func:`ks_check_v1`.
    check_significance : float
        Significance of the level check.
    ks_pvalue_abs_threshold, ks_subsample :
        Parameters of the v1 KS check.
    preferred_statistics : sequence of str
        Substrings of statistic names to favour.
    rule : {"le", "lt"}
        Decision rule used by the level check.
    v1_dependence : bool
        Reproduce v1 exactly: uncorrected V on the full table, with failures (V = -1)
        counted as independent, and isolated statistics excluded from the groups.

    Returns
    -------
    SelectionResult

    Raises
    ------
    SelectionError
        If no group passes the calibration check.
    """
    P = np.asarray(pvalues, dtype=np.float64)
    keys = list(keys)
    if P.ndim != 2 or P.shape[1] != len(keys):
        raise ValueError("pvalues must have shape (n_images, len(keys))")
    if np.isnan(P).any():
        raise ValueError("selection p-values contain NaN")
    m, M = P.shape
    notes: List[str] = []

    if v1_dependence:
        from .legacy import dependence_matrix_v1, maximal_cliques_v1

        V = dependence_matrix_v1(P, bins=dependence_bins)
        groups = maximal_cliques_v1(keys, V, cramers_v_threshold)
    else:
        V = dependence_matrix(P, bins=dependence_bins, bias_correction=bias_correction)
        G = independence_graph(keys, V, cramers_v_threshold)
        groups = maximal_cliques(G, order=keys)
        if np.isnan(V[~np.eye(M, dtype=bool)]).any():
            notes.append("some pairwise dependences could not be measured and were treated as dependent")

    candidates: List[Dict] = []
    for position, group in enumerate(groups):
        idx = [keys.index(k) for k in group]
        scores = aggregate(P[:, idx], aggregation, stouffer_clip=stouffer_clip)
        if calibration_check == "level":
            check = level_check(scores, alpha, check_significance, rule=rule)
        elif calibration_check == "ks":
            check = ks_check_v1(scores, ks_pvalue_abs_threshold, min(ks_subsample, scores.size))
        elif calibration_check == "none":
            check = {"check": "none", "passed": True}
        else:
            raise ValueError(f"unknown calibration_check {calibration_check!r}")
        sub = V[np.ix_(idx, idx)]
        off = sub[~np.eye(len(idx), dtype=bool)]
        mean_v = float(np.nanmean(off)) if off.size else 0.0
        preferred = _matched_preferred(group, preferred_statistics)
        # Higher is better: preferred hits, size, less dependence, earlier position.
        # v1 broke ties by the order of networkx.find_cliques only.
        rank_key = (
            (len(preferred), len(group), -position)
            if v1_dependence
            else (len(preferred), len(group), -mean_v, -position)
        )
        candidates.append(
            {
                "group": list(group),
                "size": len(group),
                "preferred_matched": preferred,
                "mean_cramers_v": mean_v,
                **check,
                "rank_key": rank_key,
            }
        )

    passing = [c for c in candidates if c["passed"]]
    if not passing:
        raise SelectionError(
            f"none of the {len(candidates)} candidate groups passed the {calibration_check!r} calibration "
            f"check on {m} selection images. Consider a lower cramers_v_threshold (stricter independence), "
            f"minimum-p aggregation, or more selection images."
        )
    best = max(passing, key=lambda c: c["rank_key"])
    selected = list(best["group"])

    rho_bar = float("nan")
    if len(selected) >= 2:
        idx = [keys.index(k) for k in selected]
        rho_bar, _ = probit_correlation(P[:, idx], clip=0.5 / m)
    return SelectionResult(
        selected=selected,
        candidates=candidates,
        keys=keys,
        cramers_v=V,
        n_images=m,
        rho_bar=rho_bar,
        notes=notes,
    )
