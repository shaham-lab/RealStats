"""Tests of realstats.guarantees: every number of the paper's Table 1 and Section 5."""
import math

import pytest

from realstats import guarantees as G


@pytest.mark.parametrize(
    "K, thm1, thm2, necessary",
    [(5, 423_866, 18_156, 198), (10, 1_917_269, 40_512, 352), (20, 8_556_304, 89_424, 642)],
)
def test_table1(K, thm1, thm2, necessary):
    alpha = delta = 0.05
    eta = alpha / 2
    assert G.theorem1_required_n(K, delta, eta) == thm1
    assert G.theorem2_required_n(K, alpha, delta, eta) == thm2
    assert G.theorem3_necessary_n(K, G.alpha_bar(alpha) + eta, delta) == necessary


@pytest.mark.parametrize(
    "alpha, thm2, thm1",
    [(0.05, 0.073, 0.134), (0.01, 0.023, 0.094), (0.001, 0.0087, 0.085)],
)
def test_operating_point_of_realstats(alpha, thm2, thm1):
    """n = 27,868 reference images, K = 4 statistics selected from M = 12 on the same images."""
    n, K, M, delta = 27_868, 4, 12, 0.05
    assert G.theorem2_fpr_bound(n, K, alpha, delta, M=M) == pytest.approx(thm2, abs=6e-4 if alpha > 0.002 else 6e-5)
    assert G.theorem1_fpr_bound(n, K, alpha, delta, union_size=M) == pytest.approx(thm1, abs=6e-4)


def test_theorem2_bound_dominates_the_simulated_quantile():
    # The bound must hold for independent statistics (a special case of "any dependence").
    for n, K, alpha in ((2_000, 3, 0.05), (20_000, 10, 0.01)):
        q95 = G.simulate_minp_fpr_quantile(n, K, alpha, 0.95, n_sims=50_000)
        assert q95 <= G.theorem2_fpr_bound(n, K, alpha, 0.05)


def test_simulated_requirement_of_table1_is_met():
    # Table 1: for K = 10, alpha = delta = 0.05, every n >= 1,204 meets FPR <= alpha_bar + alpha/2.
    target = G.alpha_bar(0.05) + 0.025
    assert G.simulate_minp_fpr_quantile(1_204, 10, 0.05, 0.95, n_sims=100_000) <= target + 0.002


def test_stouffer_inflation_numbers():
    vals = [G.stouffer_fpr_under_correlation(0.05, 10, r) for r in (0.0, 0.02, 0.05, 0.1)]
    assert vals[0] == pytest.approx(0.05)
    assert [round(v, 3) for v in vals[1:]] == [0.065, 0.086, 0.116]
    assert G.stouffer_fpr_under_correlation(0.05, 10, -0.05) < 0.05
    # identical statistics
    assert G.stouffer_fpr_under_correlation(0.05, 10, 1.0) == pytest.approx(0.30, abs=0.005)


def test_alpha_bar_gap_and_theorem3_closed_form():
    for alpha in (0.1, 0.05, 0.01):
        gap = G.alpha_bar(alpha) - alpha
        assert 0 < gap <= alpha ** 2 / (2 * (1 - alpha))
    for K in (1, 5, 20):
        for r in (0.01, 0.0763):
            n = G.theorem3_necessary_n(K, r, 0.05)
            assert n > (2 * K - 1 / 3) * (1 - r) / r


def test_bonferroni_variant_has_no_alpha_squared_term():
    n, K, alpha, delta = 50_000, 4, 0.05, 0.05
    sidak = G.theorem2_fpr_bound(n, K, alpha, delta)
    bonf = G.theorem2_fpr_bound(n, K, alpha, delta, correction="bonferroni")
    assert bonf < sidak
    assert bonf == pytest.approx(alpha + K * G.rho_n(n, K, alpha, delta, correction="bonferroni"))


def test_union_over_candidates_and_power_threshold():
    assert G.log_term(4, 0.05, M=12) == pytest.approx(math.log(4 * 144 / 0.05))
    with pytest.raises(ValueError):
        G.log_term(4, 0.05, M=3)
    tau = G.theorem2_power_threshold(27_868, 4, 0.05, 0.05)
    assert 0 < tau < 0.0128


def test_invalid_arguments():
    with pytest.raises(ValueError):
        G.theorem3_necessary_n(5, 0.05, 0.6)
    with pytest.raises(ValueError):
        G.alpha_bar(1.0)
    with pytest.raises(ValueError):
        G.theorem2_required_n(5, 0.05, 0.05, eta=0.0)
