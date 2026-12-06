"""End-to-end tests of realstats.RealStatsDetector on synthetic statistics."""
import json
import warnings

import numpy as np
import pytest

from realstats import RealStatsConfig, RealStatsDetector
from realstats.selection import SelectionError

KEYS = [f"stat{j}" for j in range(6)]


def make_stats(n, rng, shift=None):
    """Six statistics on n images; stat0 and stat1 are nearly identical, the rest independent.

    ``shift`` (dict name -> float) shifts statistics to simulate fake images.
    """
    z = rng.standard_normal((n, 6))
    z[:, 1] = z[:, 0] + 0.05 * rng.standard_normal(n)
    stats = {k: z[:, j].copy() for j, k in enumerate(KEYS)}
    for k, d in (shift or {}).items():
        stats[k] += d
    return stats


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    ref = make_stats(20_000, rng)
    ids = [f"ref/{i}.png" for i in range(20_000)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(ref, image_ids=ids)
    return det, ref, ids


def test_selection_and_split(fitted):
    det, _, _ = fitted
    assert len(det.selected_) == 5 and not {"stat0", "stat1"} <= set(det.selected_)
    r = det.report_
    assert r["n_selection_images"] + r["n_calibration_images"] == 20_000
    assert all(c.n == r["n_calibration_images"] for c in det.cdfs_.values())


def test_type_I_error_on_fresh_real_images_is_within_the_certificate(fitted):
    det, _, _ = fitted
    test = make_stats(300_000, np.random.default_rng(1))
    res = det.evaluate_real(test, name="fresh real images")
    bound = det.report_["guarantees"]["type_I_bound_without_shift"]
    assert res["ci_low"] <= 0.0515 and res["fpr"] <= bound
    assert det.report_["real_image_checks"][-1]["name"] == "fresh real images"


def test_power_against_a_shift_in_one_statistic(fitted):
    det, _, _ = fitted
    fakes = make_stats(5000, np.random.default_rng(2), shift={"stat3": 4.0})
    assert det.predict(fakes).mean() > 0.6  # one atypical statistic is enough for minimum-p


def test_inference_mode_reproduces_the_fitted_detector(fitted):
    det, ref, ids = fitted
    again = RealStatsDetector(det.config).fit(ref, image_ids=ids, selected=det.selected_)
    test = make_stats(1000, np.random.default_rng(3))
    np.testing.assert_allclose(again.score(test), det.score(test))
    # The order of the reference images does not matter either.
    perm = np.random.default_rng(4).permutation(len(ids))
    ref_p = {k: v[perm] for k, v in ref.items()}
    again_p = RealStatsDetector(det.config).fit(ref_p, image_ids=[ids[i] for i in perm], selected=det.selected_)
    np.testing.assert_allclose(again_p.score(test), det.score(test))


def test_report_is_json_serializable_and_readable(fitted, tmp_path):
    det, _, _ = fitted
    path = tmp_path / "report.json"
    det.to_json(str(path))
    report = json.loads(path.read_text())
    assert report["K"] == 5 and report["guarantees"]["type_I_bound_without_shift"] < 0.1
    text = det.format_report()
    assert "certified FPR" in text and "stat" in text


def test_nan_handling():
    rng = np.random.default_rng(5)
    ref = make_stats(3000, rng)
    bad = dict(ref)
    bad["stat2"] = bad["stat2"].copy()
    bad["stat2"][0] = np.nan
    with pytest.raises(ValueError):
        RealStatsDetector().fit(bad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(RealStatsConfig(selection="none")).fit(ref)
    test = make_stats(10, rng)
    test["stat4"][3] = np.nan
    with pytest.warns(UserWarning, match="NaN"):
        scores = det.score(test)
    assert np.isnan(scores[3])
    with pytest.warns(UserWarning):
        assert not det.predict(test)[3]


def test_reuse_mode_pays_a_union_bound_and_small_sets_warn():
    rng = np.random.default_rng(6)
    ref = make_stats(1000, rng)
    with pytest.warns(UserWarning):
        det = RealStatsDetector(RealStatsConfig(selection="reuse", alpha=0.01)).fit(ref)
    g = det.report_["guarantees"]
    assert g["selection_reused_calibration_images"] and g["union_bound_over_candidates"] == 6
    assert any("smaller than" in w or "exceeds twice" in w for w in det.report_["warnings"])


def test_stouffer_reports_dependence_and_no_bound():
    rng = np.random.default_rng(7)
    z = rng.standard_normal((20_000, 6))
    shared = rng.standard_normal(20_000)
    stats = {f"s{j}": z[:, j] + 0.35 * shared for j in range(6)}  # mild common dependence
    cfg = RealStatsConfig(aggregation="stouffer", cramers_v_threshold=1.0, calibration_check="none", tail="left")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(cfg).fit(stats)
    g = det.report_["guarantees"]
    assert g["type_I_bound_without_shift"] is None
    assert g["rho_bar_probit_selection_images"] > 0.05
    assert g["predicted_type_I_error_from_rho_bar"] > 0.06
    # With the level check on, the same correlated group is rejected.
    with pytest.raises(SelectionError):
        RealStatsDetector(cfg.replace(calibration_check="level")).fit(stats)


def test_stouffer_clip_auto():
    rng = np.random.default_rng(8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(RealStatsConfig(aggregation="stouffer", selection="none")).fit(make_stats(4000, rng))
    assert det.stouffer_clip_ == pytest.approx(0.5 / 4000)


def test_config_validation():
    with pytest.raises(ValueError):
        RealStatsConfig(aggregation="fisher")
    with pytest.raises(ValueError):
        RealStatsConfig(alpha=0.0)
    with pytest.raises(ValueError):
        RealStatsConfig(ecdf="binned")  # binned requires the v1 plug-in tie rule
    with pytest.raises(ValueError):
        RealStatsConfig(stouffer_clip=0.7)
    cfg = RealStatsConfig.legacy("manual-stouffer", alpha=0.01)
    assert cfg.aggregation == "v1-manual-stouffer" and cfg.v1_selection and cfg.alpha == 0.01
