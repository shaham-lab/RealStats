"""Tests of realstats.selection: splitting, dependence screening, groups, calibration checks."""
import networkx as nx
import numpy as np
import pytest
from scipy.stats import norm

from realstats.ecdf import EmpiricalCDF
from realstats.selection import (
    SelectionError,
    cramers_v,
    dependence_matrix,
    independence_graph,
    level_check,
    maximal_cliques,
    select_statistics,
    split_reference,
    stable_unit_hash,
)


def in_sample_pvalues(X):
    return np.column_stack([EmpiricalCDF(X[:, j]).pvalues(X[:, j], ties="plugin") for j in range(X.shape[1])])


def gaussian_stats(n, corr, rng):
    L = np.linalg.cholesky(corr)
    return rng.standard_normal((n, corr.shape[0])) @ L.T


# ---------------------------------------------------------------------- splitting
def test_split_by_ids_is_deterministic_disjoint_and_order_free():
    ids = [f"data/img_{i:05d}.png" for i in range(5000)]
    s1 = split_reference(image_ids=ids, fraction=0.3, seed=7)
    s2 = split_reference(image_ids=list(reversed(ids)), fraction=0.3, seed=7)
    assert set(s1.selection).isdisjoint(s1.calibration)
    assert len(s1.selection) + len(s1.calibration) == len(ids)
    assert abs(s1.n_selection / len(ids) - 0.3) < 0.03
    # Membership depends on the id only, not on the order of the list.
    sel1 = {ids[i] for i in s1.selection}
    sel2 = {ids[::-1][i] for i in s2.selection}
    assert sel1 == sel2
    assert split_reference(image_ids=ids, fraction=0.3, seed=8).selection.tolist() != s1.selection.tolist()


def test_split_without_ids_and_validation():
    s = split_reference(n=100, fraction=0.25, seed=0)
    assert s.n_selection == 25 and s.n_calibration == 75
    with pytest.raises(ValueError):
        split_reference(n=100, fraction=1.5)
    with pytest.raises(ValueError):
        split_reference(n=3, fraction=0.3)


def test_stable_unit_hash_range_and_stability():
    u = stable_unit_hash("a/b.png", 0)
    assert 0.0 <= u < 1.0 and u == stable_unit_hash("a/b.png", 0) != stable_unit_hash("a/b.png", 1)


# ---------------------------------------------------------------------- dependence
def test_cramers_v_independent_and_dependent():
    rng = np.random.default_rng(0)
    x, y = rng.random(5000), rng.random(5000)
    assert cramers_v(x, y, bins=15) < 0.035  # null 95% quantile is about 0.02 at this n
    uncorrected = cramers_v(x, y, bins=15, bias_correction=False)
    assert abs(uncorrected - np.sqrt(14 / 5000)) < 0.015  # the null bias of the uncorrected V
    assert cramers_v(x, x, bins=15) > 0.9
    z = rng.standard_normal((5000, 2)) @ np.linalg.cholesky([[1, 0.8], [0.8, 1]]).T
    p = 2 * np.minimum(norm.cdf(z), norm.sf(z))
    assert cramers_v(p[:, 0], p[:, 1]) > 0.1


def test_degenerate_table_gives_nan_and_no_edge():
    x = np.full(100, 0.5)
    assert np.isnan(cramers_v(x, np.random.default_rng(0).random(100)))
    V = np.array([[0.0, np.nan], [np.nan, 0.0]])
    G = independence_graph(["a", "b"], V, threshold=0.1)
    assert G.number_of_edges() == 0


def test_dependence_matrix_symmetric():
    rng = np.random.default_rng(1)
    V = dependence_matrix(rng.random((2000, 4)), bins=10)
    np.testing.assert_allclose(V, V.T)
    assert np.all(np.diag(V) == 0)


def test_maximal_cliques_include_isolated_statistics():
    G = nx.Graph()
    G.add_nodes_from(["a", "b", "c", "d"])
    G.add_edges_from([("a", "b"), ("b", "c"), ("a", "c")])
    cliques = maximal_cliques(G, order=["a", "b", "c", "d"])
    assert cliques == [["a", "b", "c"], ["d"]]


# ---------------------------------------------------------------------- checks
def test_level_check():
    rng = np.random.default_rng(2)
    ok = level_check(rng.random(20000), alpha=0.05)
    assert ok["passed"] and abs(ok["rate"] - 0.05) < 0.01
    inflated = np.where(rng.random(20000) < 0.08, 0.0, 1.0)
    bad = level_check(inflated, alpha=0.05)
    assert not bad["passed"] and bad["binomial_pvalue"] < 1e-6


# ---------------------------------------------------------------------- selection
def test_selection_drops_a_near_duplicate_statistic():
    rng = np.random.default_rng(3)
    corr = np.eye(5)
    corr[0, 1] = corr[1, 0] = 0.95
    P = in_sample_pvalues(gaussian_stats(6000, corr, rng))
    res = select_statistics(P, ["s0", "s1", "s2", "s3", "s4"], cramers_v_threshold=0.05)
    assert len(res.selected) == 4
    assert not {"s0", "s1"} <= set(res.selected)
    assert {"s2", "s3", "s4"} <= set(res.selected)


def test_preferred_statistics_break_ties():
    rng = np.random.default_rng(4)
    corr = np.eye(3)
    corr[0, 1] = corr[1, 0] = 0.95
    P = in_sample_pvalues(gaussian_stats(6000, corr, rng))
    keys = ["RIGID.DINO.05", "RIGID.CLIP.05", "other"]
    res = select_statistics(P, keys, cramers_v_threshold=0.05, preferred_statistics=["RIGID.CLIP.05"])
    assert "RIGID.CLIP.05" in res.selected and "RIGID.DINO.05" not in res.selected


def test_single_statistic_is_selected_when_all_pairs_are_dependent():
    rng = np.random.default_rng(5)
    z = rng.standard_normal((4000, 1))
    X = np.hstack([z, z + 0.01 * rng.standard_normal((4000, 1))])
    res = select_statistics(in_sample_pvalues(X), ["a", "b"], cramers_v_threshold=0.05)
    assert len(res.selected) == 1  # v1 failed here ("No valid groups found")


def test_level_check_rejects_correlated_stouffer_groups():
    rng = np.random.default_rng(6)
    K = 10
    corr = np.full((K, K), 0.25) + 0.75 * np.eye(K)
    z = gaussian_stats(20000, corr, rng)
    P = norm.cdf(z)  # one-sided p-values with probit correlation 0.25
    keys = [f"s{j}" for j in range(K)]
    with pytest.raises(SelectionError):
        select_statistics(P, keys, aggregation="stouffer", stouffer_clip=1e-6, cramers_v_threshold=1.0)
    # Minimum-p passes the same check, as the theory predicts.
    res = select_statistics(P, keys, aggregation="minp", cramers_v_threshold=1.0)
    assert len(res.selected) == K and res.rho_bar > 0.2
