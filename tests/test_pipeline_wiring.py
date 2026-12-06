"""Wiring of stat_test.py: statistics -> RealStatsDetector -> results, without a GPU.

The statistic computation (torch models, data loaders) is replaced by precomputed values, so
this test checks everything that happens after the statistics are computed: key handling,
selection, the reference split shared by pipeline and inference, scores and reports. If
torch or tqdm are not installed, minimal stand-ins are registered so that stat_test.py can
be imported; they are never called.
"""
import json
import sys
import types
import warnings

import numpy as np
import pytest

from realstats import RealStatsConfig


def _install_import_stubs():
    try:
        import torch  # noqa: F401
    except ImportError:
        torch = types.ModuleType("torch")
        torch.manual_seed = lambda seed: None
        torch.device = lambda name: name
        torch.stack = np.stack
        torch.cuda = types.SimpleNamespace(empty_cache=lambda: None, is_available=lambda: False,
                                           manual_seed=lambda s: None, manual_seed_all=lambda s: None)
        torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False, benchmark=False))
        data = types.ModuleType("torch.utils.data")
        data.Dataset = type("Dataset", (), {})
        data.DataLoader = type("DataLoader", (), {})
        utils = types.ModuleType("torch.utils")
        utils.data = data
        torch.utils = utils
        sys.modules.update({"torch": torch, "torch.utils": utils, "torch.utils.data": data})
    try:
        import tqdm  # noqa: F401
    except ImportError:
        tqdm = types.ModuleType("tqdm")
        tqdm.tqdm = lambda iterable=None, *a, **k: iterable
        sys.modules["tqdm"] = tqdm


@pytest.fixture(scope="module")
def stat_test():
    _install_import_stubs()
    import stat_test as module

    return module


class FakeDataset:
    """A dataset whose statistics are known in advance."""

    def __init__(self, values, prefix):
        self.values = values
        n = len(next(iter(values.values())))
        self.image_paths = [f"data/{prefix}/{i:06d}.png" for i in range(n)]


def make_values(n, rng, shift=0.0):
    z = rng.standard_normal((n, 4))
    z[:, 1] = z[:, 0] + 0.05 * rng.standard_normal(n)  # S0 and S1 nearly identical
    z[:, 3] += shift
    return {f"S{j}": z[:, j].astype(np.float32) for j in range(4)}


@pytest.fixture()
def fake_preprocess(stat_test, monkeypatch):
    calls = []

    def fake(dataset, batch_size, combinations, max_workers, num_data_workers, pkl_dir="pkls", sort=True, seed=42,
             cache_suffix="", noise_seeding="per_batch"):
        calls.append({"n": len(dataset.image_paths), "combinations": list(combinations), "noise_seeding": noise_seeding})
        out = {stat_test.get_unique_id(c["patch_size"], c["statistic"], seed): dataset.values[c["statistic"]][:, None]
               for c in combinations}
        return {k: out[k] for k in sorted(out)} if sort else out

    monkeypatch.setattr(stat_test, "patch_parallel_preprocess", fake)
    return calls


def test_batch_noise_seed_and_cache_suffix(stat_test):
    s = stat_test.batch_noise_seed(0, "RIGID.DINO.05", 512, ["a.png", "b.png"])
    assert s == stat_test.batch_noise_seed(0, "RIGID.DINO.05", 512, ["a.png", "b.png"])
    assert s != stat_test.batch_noise_seed(0, "RIGID.CLIP.05", 512, ["a.png", "b.png"])  # other statistic
    assert s != stat_test.batch_noise_seed(0, "RIGID.DINO.05", 512, ["c.png", "d.png"])  # other images
    assert 0 <= s < 2 ** 63
    assert stat_test._cache_suffix("", "per_batch") == stat_test.NOISE_CACHE_TAG
    assert stat_test._cache_suffix("__jpeg_q50", "legacy") == "__jpeg_q50"
    with pytest.raises(ValueError):
        stat_test._cache_suffix("", "random")


def test_pipeline_then_inference(stat_test, fake_preprocess, tmp_path):
    rng = np.random.default_rng(0)
    reference = FakeDataset(make_values(12_000, rng), "ref")
    test_real, test_fake = make_values(4000, rng), make_values(1000, rng, shift=5.0)
    inference = FakeDataset({k: np.concatenate([test_real[k], test_fake[k]]) for k in test_real}, "test")
    labels = np.r_[np.zeros(4000), np.ones(1000)]
    cfg = RealStatsConfig(alpha=0.05)
    report_path = tmp_path / "report.json"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stat_test.main_multiple_patch_test(
            reference, inference, statistics=["S0", "S1", "S2", "S3"], patch_sizes=[512], return_logits=True,
            realstats_config=cfg, report_path=str(report_path), seed=0,
        )
    keys = res["detector"].selected_
    assert res["n_tests"] == len(keys) == 3
    assert not {stat_test.get_unique_id(512, "S0", 0), stat_test.get_unique_id(512, "S1", 0)} <= set(keys)
    np.testing.assert_allclose(res["scores"], 1 - res["pvalues"])
    assert res["per_statistic_pvalues"].shape == (5000, 3)
    # Only the selected statistics are computed on the test images.
    assert [c["statistic"] for c in fake_preprocess[-1]["combinations"]] == [k.split("=")[1].split("_")[0] for k in keys]
    flagged = res["detector"].decide(res["pvalues"])
    assert flagged[labels == 0].mean() < 0.07 and flagged[labels == 1].mean() > 0.9
    assert json.loads(report_path.read_text())["K"] == 3

    # inference.py path: same keys, same split -> the same detector and the same scores.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf = stat_test.inference_multiple_patch_test(reference, inference, keys, return_logits=True,
                                                      realstats_config=cfg, seed=0)
    np.testing.assert_allclose(inf["pvalues"], res["pvalues"])
    assert inf["report"]["n_calibration_images"] == res["report"]["n_calibration_images"]


def test_inference_rejects_keys_that_do_not_match_the_run(stat_test, fake_preprocess):
    rng = np.random.default_rng(2)
    reference = FakeDataset(make_values(500, rng), "ref")
    inference = FakeDataset(make_values(50, rng), "test")
    wrong_seed_key = stat_test.get_unique_id(512, "S0", 38)
    with pytest.raises(ValueError, match="none of the --independent_keys"):
        stat_test.inference_multiple_patch_test(reference, inference, [wrong_seed_key], seed=0)


def test_v1_keyword_arguments_still_work(stat_test, fake_preprocess):
    rng = np.random.default_rng(1)
    reference = FakeDataset(make_values(5000, rng), "ref")
    inference = FakeDataset(make_values(300, rng), "test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stat_test.main_multiple_patch_test(
            reference, inference, statistics=["S0", "S1", "S2", "S3"], patch_sizes=[512], threshold=0.05,
            ensemble_test="manual-stouffer", chi2_bins=15, cremer_v_threshold=0.07, test_type=stat_test.TestType.BOTH, seed=0,
        )
    assert set(res) >= {"scores", "n_tests", "predictions"} and len(res["predictions"]) == 300
    assert res["detector"].config.aggregation == "stouffer"
    legacy = stat_test.config_from_legacy_kwargs(0.05, "minp", 15, 400, 0.45, 0.07, stat_test.TestType.BOTH, 0, None, legacy=True)
    assert legacy.aggregation == "v1-minp" and legacy.cdf_bins == 400
