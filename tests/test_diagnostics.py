"""Tests of realstats.diagnostics: Clopper-Pearson bounds, certificates, probit correlation."""
import numpy as np
import pytest
from scipy.stats import norm

from realstats import guarantees as G
from realstats.aggregation import aggregate
from realstats.diagnostics import clopper_pearson, fpr_summary, fpr_upper_bound, images_to_certify, probit_correlation


def test_clopper_pearson_reproduces_section_7():
    lo, hi = clopper_pearson(3231, 65028)  # pooled held-out error at alpha = 0.05: 0.0497
    assert (round(lo, 4), round(hi, 4)) == (0.0480, 0.0514)
    assert clopper_pearson(0, 10)[0] == 0.0 and clopper_pearson(10, 10)[1] == 1.0


def test_one_sided_bound_and_summary():
    ub = fpr_upper_bound(15, 304)  # 15 of 304 flagged (<= 5%)
    assert ub <= 0.075
    s = fpr_summary(np.r_[np.ones(15, bool), np.zeros(289, bool)], alpha=0.05)
    assert s["n_images"] == 304 and s["n_flagged"] == 15 and s["upper_bound_one_sided"] == pytest.approx(ub)


@pytest.mark.parametrize("alpha, expected", [(0.05, 304), (0.01, 1616), (0.001, 16197)])
def test_images_to_certify_section_7(alpha, expected):
    assert images_to_certify(alpha) == expected


def test_probit_correlation_predicts_stouffer_inflation():
    rng = np.random.default_rng(0)
    K, rho, N = 6, 0.1, 400_000
    C = np.full((K, K), rho) + (1 - rho) * np.eye(K)
    P = norm.cdf(rng.standard_normal((N, K)) @ np.linalg.cholesky(C).T)
    rho_bar, corr = probit_correlation(P)
    assert rho_bar == pytest.approx(rho, abs=0.01)
    assert corr.shape == (K, K)
    rate = np.mean(aggregate(P, "stouffer", stouffer_clip=1e-9) <= 0.05)
    assert rate == pytest.approx(G.stouffer_fpr_under_correlation(0.05, K, rho_bar), abs=0.003)
    assert np.isnan(probit_correlation(P[:, :1])[0])
