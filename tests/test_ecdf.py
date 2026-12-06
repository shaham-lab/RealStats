"""Tests of realstats.ecdf: exact ECDF, two-sided p-values, ties, and the v1 histogram CDF."""
import numpy as np
import pytest

from realstats.ecdf import BinnedCDF, EmpiricalCDF, two_sided_pvalues
from tests import v1_reference as v1


def brute_counts(ref, s):
    ref = np.asarray(ref)
    return np.array([(ref < x).sum() for x in s]), np.array([(ref <= x).sum() for x in s])


def test_counts_and_cdf_match_brute_force_with_ties():
    rng = np.random.default_rng(0)
    ref = np.round(rng.normal(size=500), 1)  # heavily tied
    s = np.concatenate([np.round(rng.normal(size=300), 1), [-10.0, 10.0]])
    cdf = EmpiricalCDF(ref)
    below, le = cdf.counts(s)
    b_below, b_le = brute_counts(ref, s)
    np.testing.assert_array_equal(below, b_below)
    np.testing.assert_array_equal(le, b_le)
    np.testing.assert_allclose(cdf.cdf(s), b_le / ref.size)
    assert cdf.n_tied == ref.size - np.unique(ref).size


def test_plugin_pvalue_is_the_paper_formula():
    rng = np.random.default_rng(1)
    ref, s = rng.normal(size=1000), rng.normal(size=1000)
    F = (ref[None, :] <= s[:, None]).mean(axis=1)
    expected = 2 * np.minimum(F, 1 - F)
    got = EmpiricalCDF(ref).pvalues(s, ties="plugin")
    np.testing.assert_allclose(got, expected)
    # without ties, randomization is a no-op
    np.testing.assert_allclose(EmpiricalCDF(ref).pvalues(s, ties="randomize", rng=np.random.default_rng(0)), expected)


def test_one_sided_tails():
    ref = np.arange(1.0, 11.0)
    cdf = EmpiricalCDF(ref)
    np.testing.assert_allclose(cdf.pvalues([3.0], tail="left", ties="plugin"), [0.3])
    np.testing.assert_allclose(cdf.pvalues([3.0], tail="right", ties="plugin"), [0.7])


def test_values_outside_the_reference_range_get_zero_in_both_tails():
    cdf = EmpiricalCDF(np.linspace(0, 1, 101))
    for ties in ("randomize", "conservative", "plugin"):
        np.testing.assert_array_equal(cdf.pvalues([-1.0, 2.0], ties=ties), [0.0, 0.0])


def test_nan_statistics_give_nan_pvalues():
    cdf = EmpiricalCDF(np.arange(10.0))
    p = cdf.pvalues([np.nan, 5.0, np.nan])
    assert np.isnan(p[0]) and np.isnan(p[2]) and np.isfinite(p[1])
    assert np.isnan(cdf.cdf([np.nan]))[0]


def test_reference_values_must_be_finite():
    with pytest.raises(ValueError):
        EmpiricalCDF([1.0, np.nan, 3.0])
    with pytest.raises(ValueError):
        EmpiricalCDF([1.0])


def _marginal_rejection_rate(pvalue_fn, n, t, reps, rng, discrete=False):
    """P(p <= t) over reference sets and test images, by simulation."""
    hits = 0
    total = 0
    for _ in range(reps):
        if discrete:
            ref = rng.integers(0, 12, size=n).astype(float)
            s = rng.integers(0, 12, size=2000).astype(float)
        else:
            ref, s = rng.random(n), rng.random(2000)
        p = pvalue_fn(EmpiricalCDF(ref), s)
        hits += int((p <= t).sum())
        total += s.size
    return hits / total


def test_continuous_marginal_rejection_rate_matches_exact_formula():
    # For a continuous statistic the rank of a fresh image among n+1 values is uniform, so
    # P(p_hat <= t) = (2 floor(n t / 2) + 2) / (n + 1).
    rng = np.random.default_rng(2)
    n, t = 99, 0.1
    rate = _marginal_rejection_rate(lambda c, s: c.pvalues(s, ties="plugin"), n, t, 300, rng)
    exact = (2 * np.floor(n * t / 2) + 2) / (n + 1)
    assert abs(rate - exact) < 0.006


def test_randomized_ties_restore_continuous_behaviour_for_a_discrete_statistic():
    rng = np.random.default_rng(3)
    n, t = 99, 0.1
    exact = (2 * np.floor(n * t / 2) + 2) / (n + 1)
    rand = _marginal_rejection_rate(lambda c, s: c.pvalues(s, ties="randomize", rng=rng), n, t, 300, rng, discrete=True)
    cons = _marginal_rejection_rate(lambda c, s: c.pvalues(s, ties="conservative"), n, t, 300, rng, discrete=True)
    plug_right = _marginal_rejection_rate(lambda c, s: c.pvalues(s, tail="right", ties="plugin"), n, t, 300, rng, discrete=True)
    assert abs(rand - exact) < 0.008
    assert cons < exact  # ties counted against rejection
    # The plug-in right tail excludes ties at s and is anti-conservative for discrete data.
    assert plug_right > t + 0.03


def test_conformal_pvalues_never_vanish_and_are_valid():
    rng = np.random.default_rng(4)
    n = 49
    p = EmpiricalCDF(rng.random(n)).pvalues(rng.random(10000), kind="conformal")
    assert p.min() >= 2 / (n + 1) - 1e-12
    rate = _marginal_rejection_rate(lambda c, s: c.pvalues(s, kind="conformal"), n, 0.1, 300, rng)
    assert rate <= 0.1 + 0.005


def test_two_sided_pvalues_helper():
    np.testing.assert_allclose(two_sided_pvalues([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 5.0], ties="plugin"), [0.0, 1.0, 0.0])


@pytest.mark.parametrize("bins", [10, 400, 1000])
def test_binned_cdf_reproduces_v1(bins):
    rng = np.random.default_rng(5)
    ref = rng.gamma(2.0, size=3000).astype(np.float32)
    test = np.concatenate([rng.gamma(2.0, size=500), [-1.0, 0.0, 100.0]]).astype(np.float32)
    v1_cdf = {"s": v1.compute_cdf(ref, bins=bins)}
    expected = np.clip(np.array(v1.calculate_pvals_from_cdf(v1_cdf, {"s": test}, v1.TestType.BOTH))[:, 0], 0, 1)
    got = BinnedCDF(ref, bins=bins).pvalues(test)
    np.testing.assert_allclose(got, expected)


def test_binned_cdf_is_anticonservative_in_the_right_tail():
    # Inside a bin, v1 uses the CDF at the right edge, so the right-tail p-value is too small.
    rng = np.random.default_rng(6)
    ref = rng.random(10000)
    s = np.linspace(0.951, 0.999, 200)
    exact = EmpiricalCDF(ref).pvalues(s, tail="right", ties="plugin")
    binned = BinnedCDF(ref, bins=20).pvalues(s, tail="right")
    assert np.all(binned <= exact + 1e-12) and np.mean(binned < exact) > 0.9
