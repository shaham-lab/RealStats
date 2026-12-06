"""Tests of realstats.aggregation: minimum-p, Bonferroni, clipped Stouffer, v1 replicas."""
import numpy as np
import pytest
from scipy.stats import combine_pvalues

from realstats.aggregation import aggregate, aggregate_v1, minp_threshold, reject, stouffer_z
from realstats.guarantees import alpha_bar
from tests import v1_reference as v1


def test_minp_formula_and_numerical_stability():
    P = np.array([[0.2, 0.5], [1e-15, 0.9], [0.0, 0.3], [1.0, 1.0]])
    out = aggregate(P, "minp")
    np.testing.assert_allclose(out[0], 1 - 0.8 ** 2)
    np.testing.assert_allclose(out[1], 2e-15, rtol=1e-6)  # naive 1-(1-m)^K loses this
    assert out[2] == 0.0 and not np.signbit(out[2])
    assert out[3] == 1.0


def test_minp_threshold_is_exact_and_between_bonferroni_and_log_bound():
    for alpha in (0.1, 0.05, 0.01, 0.001):
        for K in (1, 2, 4, 10, 50):
            t = minp_threshold(alpha, K)
            np.testing.assert_allclose(-np.expm1(K * np.log1p(-t)), alpha, rtol=1e-12)
            assert alpha / K <= t <= alpha_bar(alpha) / K
    P = np.full((1, 4), minp_threshold(0.05, 4))
    np.testing.assert_allclose(aggregate(P, "minp"), [0.05])


def test_bonferroni():
    P = np.array([[0.01, 0.5, 0.9], [0.4, 0.6, 0.2]])
    np.testing.assert_allclose(aggregate(P, "bonferroni"), [0.03, 0.6])


def test_stouffer_matches_scipy_for_interior_pvalues():
    rng = np.random.default_rng(0)
    P = rng.uniform(0.001, 0.999, size=(50, 5))
    expected = [combine_pvalues(row, method="stouffer")[1] for row in P]
    np.testing.assert_allclose(aggregate(P, "stouffer", stouffer_clip=1e-6), expected, rtol=1e-10)


def test_stouffer_requires_and_applies_clipping():
    with pytest.raises(ValueError):
        aggregate(np.array([[0.1, 0.2]]), "stouffer")
    P = np.array([[0.0, 1.0], [0.0, 0.5]])
    out = aggregate(P, "stouffer", stouffer_clip=1e-4)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[0], 0.5)  # clip(0) and clip(1) cancel
    np.testing.assert_allclose(stouffer_z(P, 1e-4)[1] * np.sqrt(2), -3.719016, atol=1e-5)


def test_nan_propagates_and_is_never_rejected():
    P = np.array([[np.nan, 0.001], [0.001, 0.002]])
    for method, kw in (("minp", {}), ("bonferroni", {}), ("stouffer", {"stouffer_clip": 1e-6})):
        s = aggregate(P, method, **kw)
        assert np.isnan(s[0]) and np.isfinite(s[1])
        assert list(reject(s, 0.05)) == [False, True]


def test_reject_rules():
    s = np.array([0.04, 0.05, 0.06])
    assert list(reject(s, 0.05, "le")) == [True, True, False]
    assert list(reject(s, 0.05, "lt")) == [True, False, False]


def test_validation_of_inputs():
    with pytest.raises(ValueError):
        aggregate(np.array([[1.2, 0.1]]))
    with pytest.raises(ValueError):
        aggregate(np.zeros((3, 0)))
    with pytest.raises(ValueError):
        aggregate(np.array([[0.1]]), "fisher")


def test_calibration_under_independence_and_dependence():
    rng = np.random.default_rng(1)
    alpha, K, N = 0.05, 8, 400_000
    U = rng.random((N, K))
    se = np.sqrt(alpha * (1 - alpha) / N)
    assert abs(np.mean(aggregate(U, "minp") <= alpha) - alpha) < 4 * se
    assert abs(np.mean(aggregate(U, "stouffer", stouffer_clip=1e-9) <= alpha) - alpha) < 4 * se
    assert np.mean(aggregate(U, "bonferroni") <= alpha) <= alpha + 4 * se
    # Identical statistics: minimum-p becomes conservative; Stouffer is badly inflated.
    same = np.repeat(rng.random((N, 1)), K, axis=1)
    assert np.mean(aggregate(same, "minp") <= alpha) < alpha
    assert np.mean(aggregate(same, "stouffer", stouffer_clip=1e-9) <= alpha) > 0.25
    # Disjoint rejection regions (worst case for minimum-p): at most alpha_bar.
    v = rng.random(N)
    disjoint = np.column_stack([(v + j / K) % 1.0 for j in range(K)])
    rate = np.mean(aggregate(disjoint, "minp") <= alpha)
    assert rate <= alpha_bar(alpha) + 4 * se and rate > alpha


@pytest.mark.parametrize("test", ["minp", "stouffer", "manual-stouffer"])
def test_v1_replicas_match_v1_code(test):
    rng = np.random.default_rng(2)
    P = rng.random((300, 4))
    P[0, 0] = 0.0
    P[1, 1] = 1.0
    _, expected = v1.perform_ensemble_testing(P, test)
    np.testing.assert_allclose(aggregate_v1(P, test), expected)
    np.testing.assert_allclose(aggregate(P, "v1-" + test), expected)
