"""Exact replicas of the statistical layer of RealStats v1 (AISTATS 2026 release).

These functions are used only through ``RealStatsConfig.legacy()``, to regenerate the
published numbers. They reproduce v1 including its quirks, which v2 fixes:

* Cramer's V is computed on the full ``bins x bins`` table without bias correction, and a
  pair whose chi-square test fails (an empty row or column) gets V = -1, which is below any
  threshold, so the pair is treated as *independent*;
* statistics with no independent partner are dropped before the clique search, so a single
  statistic can never be selected, and the search fails if no pair is independent;
* ties between equally good groups are broken by the order of ``networkx.find_cliques``.

See ``docs/migration.md`` for a summary of all differences.
"""
from __future__ import annotations

from typing import List, Sequence

import networkx as nx
import numpy as np
from scipy.stats import chi2_contingency

__all__ = ["cramers_v_v1", "dependence_matrix_v1", "maximal_cliques_v1"]


def cramers_v_v1(x, y, bins: int) -> float:
    """v1 Cramer's V (``utils.calculate_chi2_cremer_v_and_corr``), -1 on failure."""
    try:
        table, _, _ = np.histogram2d(x, y, bins=(bins, bins), range=[[0, 1], [0, 1]])
        chi2_stat = chi2_contingency(table)[0]
        n = table.sum()
        k = min(table.shape)
        return float(np.sqrt(chi2_stat / (n * (k - 1))))
    except ValueError:
        return -1.0


def dependence_matrix_v1(pvalues, bins: int) -> np.ndarray:
    """v1 pairwise Cramer's V matrix of the columns of ``pvalues`` (zeros on the diagonal)."""
    P = np.asarray(pvalues, dtype=np.float64)
    M = P.shape[1]
    V = np.zeros((M, M))
    for i in range(M):
        for j in range(i):
            V[i, j] = V[j, i] = cramers_v_v1(P[:, i], P[:, j], bins)
    return V


def maximal_cliques_v1(keys: Sequence[str], V: np.ndarray, threshold: float) -> List[List[str]]:
    """v1 ``find_largest_independent_group_iterative(..., test_type="cramer_v")``."""
    keys = list(keys)
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    masked = V.copy()
    masked[np.tril_indices_from(masked)] = 1
    rows, cols = np.where(masked < threshold)
    graph.add_edges_from((keys[r], keys[c]) for r, c in zip(rows, cols))
    subgraph = graph.subgraph([node for node, degree in graph.degree() if degree > 0])
    return [list(c) for c in nx.find_cliques(subgraph)]
