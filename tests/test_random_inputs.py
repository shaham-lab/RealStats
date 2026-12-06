"""Randomised end-to-end checks of the detector on synthetic statistics."""
import warnings

import numpy as np
import pytest

from realstats import RealStatsConfig, RealStatsDetector


def _stats(rng, n, k, corr=0.0):
    z = rng.standard_normal((n, k))
    if corr:
        shared = rng.standard_normal(n)
        z = np.sqrt(1 - corr) * z + np.sqrt(corr) * shared[:, None]
    return {f"S{j}": z[:, j] for j in range(k)}


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("corr", [0.0, 0.5, 0.95])
def test_fpr_controlled_on_random_inputs(seed, corr):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 7))
    det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(_stats(rng, 6000, k, corr))
    res = det.evaluate_real(_stats(rng, 20000, k, corr))
    assert res["fpr"] <= det.report_["guarantees"]["type_I_bound_without_shift"]
    assert res["fpr"] < 0.08


def test_nan_statistics_not_flagged_and_power():
    rng = np.random.default_rng(0)
    det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(_stats(rng, 5000, 4))
    test = _stats(rng, 1000, 4)
    for v in test.values():
        v[:50] = np.nan
    pred = np.asarray(det.predict(test))
    assert not pred[:50].any()
    fake = _stats(rng, 1000, 4)
    for v in fake.values():
        v += 6.0
    assert np.asarray(det.predict(fake)).mean() > 0.9


def test_heavy_ties_and_constant_statistic():
    rng = np.random.default_rng(1)
    ref = _stats(rng, 4000, 3)
    ref["S0"] = np.round(ref["S0"])
    ref["S2"] = np.zeros(4000)
    det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(ref)
    test = _stats(rng, 5000, 3)
    test["S0"] = np.round(test["S0"])
    test["S2"] = np.zeros(5000)
    assert np.asarray(det.predict(test)).mean() < 0.1


def test_tiny_reference_does_not_crash():
    rng = np.random.default_rng(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(_stats(rng, 40, 3))
    assert len(np.asarray(det.predict(_stats(rng, 10, 3)))) == 10


def test_deterministic_given_seed():
    rng = np.random.default_rng(3)
    ref, test = _stats(rng, 3000, 3), _stats(rng, 500, 3)
    a = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(ref).score(test)
    b = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(ref).score(test)
    np.testing.assert_array_equal(a, b)
