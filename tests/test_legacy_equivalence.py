"""RealStatsConfig.legacy() must reproduce the v1 statistical layer exactly.

The reference implementation is a frozen copy of the v1 functions (tests/v1_reference.py).
"""
import warnings

import numpy as np
import pytest

from realstats import RealStatsConfig, RealStatsDetector
from tests import v1_reference as v1


def synthetic(n, rng):
    z = rng.standard_normal((n, 6))
    z[:, 1] = 0.9 * z[:, 0] + 0.45 * z[:, 1]       # a dependent pair
    z[:, 4] = np.round(z[:, 4], 2)                   # a tied (discretized) statistic
    return {f"PatchProcessing_statistic=S{j}_patch_size=512_seed=0": z[:, j].astype(np.float32) for j in range(6)}


def run_v1(reference, test, ensemble_test, cdf_bins, chi2_bins, ks_thr, v_thr, preferred):
    """The statistical part of v1 stat_test.main_multiple_patch_test, verbatim."""
    test_type = v1.TestType.BOTH
    reference_cdfs = {k: v1.compute_cdf(v, bins=cdf_bins, test_id=k) for k, v in reference.items()}
    tuning = np.clip(v1.calculate_pvals_from_cdf(reference_cdfs, reference, test_type), 0, 1)
    keys = list(reference.keys())
    dists = tuning.T
    chi2_p_matrix, _ = v1.compute_chi2_and_corr_matrix(keys, dists, max_workers=4, bins=chi2_bins)
    group, _, _ = v1.finding_optimal_independent_subgroup_deterministic(
        keys=keys, chi2_p_matrix=chi2_p_matrix, pvals_matrix=dists, ensemble_test=ensemble_test,
        ks_pvalue_abs_threshold=ks_thr, cremer_v_threshold=v_thr, preferred_statistics=preferred,
    )
    inference = {k: test[k] for k in group}
    pvals = np.clip(np.array(v1.calculate_pvals_from_cdf(reference_cdfs, inference, test_type)), 0, 1)
    _, scores = v1.perform_ensemble_testing(pvals, ensemble_test)
    return list(group), np.asarray(scores)


@pytest.mark.parametrize("ensemble_test", ["minp", "manual-stouffer"])
@pytest.mark.parametrize("preferred", [(), ("S3",)])
def test_legacy_mode_reproduces_v1(ensemble_test, preferred):
    rng = np.random.default_rng(11)
    reference, test = synthetic(3000, rng), synthetic(500, rng)
    params = dict(cdf_bins=400, chi2_bins=15, ks_thr=0.45, v_thr=0.07)

    np.random.seed(123)  # v1 draws the KS subsamples from NumPy's global state
    group_v1, scores_v1 = run_v1(reference, test, ensemble_test, preferred=list(preferred), **params)

    cfg = RealStatsConfig.legacy(
        ensemble_test=ensemble_test, cdf_bins=params["cdf_bins"], dependence_bins=params["chi2_bins"],
        ks_pvalue_abs_threshold=params["ks_thr"], cramers_v_threshold=params["v_thr"], preferred_statistics=preferred,
    )
    np.random.seed(123)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(cfg).fit(reference)
    assert det.selected_ == group_v1
    np.testing.assert_allclose(det.score({k: test[k] for k in det.selected_}), scores_v1, rtol=1e-12)
    # v1 decision rule: p < alpha
    np.testing.assert_array_equal(det.predict({k: test[k] for k in det.selected_}), scores_v1 < cfg.alpha)
