"""RealStats pipeline: compute statistics on images, then select, calibrate and aggregate them.

This module has two layers.

* **Statistic computation** (unchanged from v1 except for noise seeding): every candidate
  statistic is computed once per image and cached as ``.npy`` files under ``pkl_dir``
  (``preprocess_statistic``, ``patch_parallel_preprocess``).
* **Statistical layer** (rewritten in v2): everything after the statistics have been
  computed is delegated to :class:`realstats.RealStatsDetector`, which splits the real
  reference images, selects the statistics, builds exact ECDFs, aggregates p-values and
  certifies the result. See ``docs/migration.md``.

Noise seeding of randomized statistics
--------------------------------------
RIGID-type statistics compare an embedding with the embedding of a noisy copy of the image.
The theory treats the noise as part of the observation, which requires every image to get a
fresh noise draw, independent of the reference images and of the other statistics. v1
re-seeded the global generator with the same seed at the start of every statistic, so

* the *i*-th reference image and the *i*-th test image received the same noise draw, and
* all statistics (all backbones and noise levels) used the same noise draw for a given image,
  which induces dependence between statistics that the independence screening then sees.

With ``noise_seeding="per_batch"`` (default) the generator is re-seeded before every batch
from a hash of the statistic, the patch size, the run seed and the image paths in the batch.
Noise is then reproducible, does not depend on the order of the batches, and is
independent across statistics and between reference and test images. These statistics are cached in separate
directories (suffix ``__noiseseed-v2``), so v1 caches are never mixed with v2 ones;
``noise_seeding="legacy"`` reuses the v1 caches and behaviour.
"""
import gc
import hashlib
import itertools
import os
import re
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import GlobalPatchDataset, SelfPatchDataset  # noqa: F401  (GlobalPatchDataset: re-exported for v1 imports)
from processing.manifold_bias_histogram import PathBasedStatistic
from realstats import RealStatsConfig, RealStatsDetector
from statistics_factory import get_histogram_generator
from utils import compute_mean_std_dict, remove_nans_from_tests, set_seed

#: Cache-directory suffix of statistics computed with per-batch noise seeding.
NOISE_CACHE_TAG = "__noiseseed-v2"
NOISE_SEEDING_MODES = ("per_batch", "legacy")


class TestType(Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


_TAIL_OF = {TestType.LEFT: "left", TestType.RIGHT: "right", TestType.BOTH: "two-sided"}


def get_unique_id(patch_size, statistic, seed=42):
    """Generate a unique ID for processing."""
    return f"PatchProcessing_statistic={statistic}_patch_size={patch_size}_seed={seed}"


def batch_noise_seed(seed, statistic, patch_size, paths):
    """Seed of the noise generator for one batch of images (``noise_seeding="per_batch"``).

    A SHA-256 hash of the run seed, the statistic, the patch size and the image paths, so that
    the noise of a batch is reproducible and independent of other batches, other statistics,
    and the reference/test split. (Only images missing from the cache are computed, so the
    seed depends on which images of the batch were already cached.)
    """
    text = f"{seed}|{statistic}|{patch_size}|" + "|".join(map(str, paths))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def _cache_suffix(cache_suffix, noise_seeding):
    if noise_seeding not in NOISE_SEEDING_MODES:
        raise ValueError(f"noise_seeding must be one of {NOISE_SEEDING_MODES}, got {noise_seeding!r}")
    return (cache_suffix or "") + (NOISE_CACHE_TAG if noise_seeding == "per_batch" else "")


def preprocess_statistic(dataset, batch_size, statistic, num_data_workers, patch_size, pkl_dir, seed=42, cache_suffix="", noise_seeding="per_batch"):
    """Compute (or load from the cache) one statistic for every image of ``dataset``.

    Returns an array of shape ``(n_images, n_patches)``. ``cache_suffix`` must already include
    the noise-seeding tag (see ``patch_parallel_preprocess``).
    """
    set_seed(seed)

    unique_id = get_unique_id(patch_size, statistic, seed)
    combo_dir_name = f"{unique_id}{cache_suffix}" if cache_suffix else unique_id
    combo_dir = os.path.join(pkl_dir, combo_dir_name)
    results = []

    expected_stat_paths = [
        os.path.join(combo_dir, os.path.splitext(p.lstrip(os.sep))[0] + ".npy")
        for p in dataset.image_paths
    ]

    if all(os.path.exists(p) for p in expected_stat_paths):
        first = np.load(expected_stat_paths[0], mmap_mode=None)
        results = np.empty((len(expected_stat_paths),) + first.shape, dtype=first.dtype)
        results[0] = first
        for i, p in enumerate(expected_stat_paths[1:], 1):
            results[i] = np.load(p, mmap_mode=None)
        assert results.shape[0] == len(expected_stat_paths), f"Expected {len(expected_stat_paths)} samples, got {results.shape[0]}"
        return results

    if noise_seeding == "per_batch" and NOISE_CACHE_TAG in (cache_suffix or ""):
        legacy_dir = os.path.join(pkl_dir, combo_dir_name.replace(NOISE_CACHE_TAG, ""))
        if os.path.isdir(legacy_dir) and not os.path.isdir(combo_dir):
            print(f"[INFO] {statistic}: found a v1 cache at {legacy_dir}; computing v2 (per-batch noise) "
                  "statistics in a new directory. Pass --noise_seeding legacy to reuse the v1 cache.")

    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_data_workers)

    histogram_generator = get_histogram_generator(statistic)
    if histogram_generator is None:
        return None

    is_path_based = isinstance(histogram_generator, PathBasedStatistic)

    for images, _, paths in tqdm(data_loader, desc=f"Processing {statistic}", unit="batch", total=len(data_loader), leave=False):
        B, P = images.shape[:2]

        cached = [None] * B
        to_compute = []

        for i, path in enumerate(paths):
            stat_path = os.path.join(combo_dir, os.path.splitext(path.lstrip(os.sep))[0] + ".npy")
            if os.path.exists(stat_path):
                cached[i] = np.load(stat_path, mmap_mode=None)
            else:
                to_compute.append((i, path, stat_path))

        if to_compute:
            idxs = [i for i, _, _ in to_compute]

            if is_path_based:
                lookup_paths = [path for _, path, _ in to_compute]
                scores = histogram_generator.lookup(lookup_paths)
                hist = np.repeat(np.asarray(scores, dtype=np.float32)[:, None], P, axis=1)
            else:
                imgs = images[idxs].view(len(idxs) * P, *images.shape[2:])
                imgs = imgs.to(histogram_generator.device)
                if noise_seeding == "per_batch":
                    # Fresh, reproducible noise for this batch: independent of other batches,
                    # other statistics, and the reference/test split.
                    torch.manual_seed(batch_noise_seed(seed, statistic, patch_size, [p for _, p, _ in to_compute]))
                hist = histogram_generator.preprocess(imgs)
                hist = hist.reshape(len(idxs), P)

            for (i, _, stat_path), h in zip(to_compute, hist):
                os.makedirs(os.path.dirname(stat_path), exist_ok=True)
                np.save(stat_path, h)
                cached[i] = h

        results.extend(cached)

    torch.cuda.empty_cache()
    gc.collect()
    stacked = np.stack(results, axis=0)

    assert stacked.shape[0] == len(expected_stat_paths), f"Expected {len(expected_stat_paths)} samples, got {stacked.shape[0]}"
    return stacked


# ---------------------------------------------------------------------------------------
# v1 histogram-CDF p-value helpers, kept for scripts that import them. The pipeline itself
# uses realstats.EmpiricalCDF (exact ECDF) unless --legacy / --ecdf binned is requested.
# ---------------------------------------------------------------------------------------
def calculate_cdfs_pvalues(real_population_cdfs, input_samples_values, test_type=TestType.LEFT):
    """v1: p-values of one sample against histogram CDFs (see realstats.BinnedCDF)."""
    p_values_per_test = []
    for descriptor, sample in input_samples_values.items():
        _, bin_edges, population_cdf = real_population_cdfs[descriptor]

        bin_index = np.clip(np.digitize(sample, bin_edges) - 1, 0, len(population_cdf) - 1)
        pvalue = None

        if test_type == TestType.LEFT:
            pvalue = population_cdf[bin_index]
        elif test_type == TestType.RIGHT:
            pvalue = 1 - population_cdf[bin_index]
        elif test_type == TestType.BOTH:
            left_p_values = population_cdf[bin_index]
            right_p_values = 1 - left_p_values
            pvalue = np.minimum(left_p_values, right_p_values) * 2

        p_values_per_test.append(pvalue)

    return p_values_per_test


def validate_real_population_cdfs(real_population_cdfs, input_samples):
    """Ensure all descriptors in input samples are present in real_population_cdfs."""
    sample_descriptors = set(input_samples[0].keys())
    missing_descriptors = sample_descriptors - real_population_cdfs.keys()
    if missing_descriptors:
        raise KeyError(f"Descriptors missing in real_population_cdfs: {missing_descriptors}")


def calculate_pvals_from_cdf(real_population_cdfs, samples_histogram, test_type=TestType.LEFT):
    """v1: p-values of all samples against histogram CDFs."""
    input_samples = [dict(zip(samples_histogram.keys(), values)) for values in zip(*samples_histogram.values())]
    validate_real_population_cdfs(real_population_cdfs, input_samples)
    return [calculate_cdfs_pvalues(real_population_cdfs, sample, test_type) for sample in tqdm(input_samples, desc="Calculating P-values")]


def generate_combinations(patch_sizes, statistics):
    """Generate all combinations for the training phase."""
    return [{'patch_size': patch_size, 'statistic': statistic} for patch_size, statistic in itertools.product(patch_sizes, statistics)]


def interpret_keys_to_combinations(independent_keys_group):
    """Convert independent keys to relevant test combinations and preserve order while removing duplicates."""
    seen = set()
    combinations = []

    for key in independent_keys_group:
        match = re.match(r"PatchProcessing_statistic=([\w.]+)_patch_size=(\d+)", key)
        if match:
            statistic, patch_size = match.groups()
            key_tuple = (statistic, int(patch_size))
            if key_tuple not in seen:
                seen.add(key_tuple)
                combinations.append({'statistic': statistic, 'patch_size': int(patch_size)})

    return combinations


def patch_parallel_preprocess(original_dataset, batch_size, combinations, max_workers, num_data_workers, pkl_dir='pkls', sort=True, seed=42, cache_suffix="", noise_seeding="per_batch"):
    """Compute the statistics of ``combinations`` on ``original_dataset`` in parallel processes."""
    results = {}
    effective_suffix = _cache_suffix(cache_suffix, noise_seeding)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_combination = {
            executor.submit(
                preprocess_statistic, SelfPatchDataset(original_dataset, comb['patch_size']), batch_size, comb['statistic'],
                num_data_workers, comb['patch_size'], pkl_dir, seed, effective_suffix, noise_seeding,
            ): comb
            for comb in combinations
        }

        failed = []
        for future in tqdm(as_completed(future_to_combination), total=len(future_to_combination), desc="Processing..."):
            combination = future_to_combination[future]
            unique_id = get_unique_id(combination['patch_size'], combination['statistic'], seed)
            try:
                results[unique_id] = future.result()
            except Exception:
                failed.append(combination)
                print(f"Combination {combination}, generated an exception:\n{traceback.format_exc()}")

        if failed:
            raise RuntimeError(f"{len(failed)} statistic computation(s) failed (see the tracebacks above): {failed}. "
                               "Refusing to continue with a silently reduced set of statistics.")

        results = {k: v for k, v in results.items() if v is not None}

        if sort:
            results = {k: results[k] for k in sorted(results)}

    return results


# ---------------------------------------------------------------------------------------
# Statistical layer
# ---------------------------------------------------------------------------------------
def config_from_legacy_kwargs(threshold=0.05, ensemble_test='minp', chi2_bins=10, cdf_bins=500, ks_pvalue_abs_threshold=0.25,
                              cremer_v_threshold=0.05, test_type=TestType.BOTH, seed=42, preferred_statistics=None, legacy=False):
    """Build a :class:`RealStatsConfig` from the v1 keyword arguments of this module."""
    common = dict(
        alpha=threshold,
        tail=_TAIL_OF[test_type],
        cdf_bins=cdf_bins,
        dependence_bins=chi2_bins,
        cramers_v_threshold=cremer_v_threshold,
        ks_pvalue_abs_threshold=ks_pvalue_abs_threshold,
        preferred_statistics=tuple(preferred_statistics or ()),
        seed=seed,
    )
    if legacy:
        return RealStatsConfig.legacy(ensemble_test=ensemble_test, **common)
    aggregation = {"minp": "minp", "bonferroni": "bonferroni", "stouffer": "stouffer", "manual-stouffer": "stouffer"}[ensemble_test]
    return RealStatsConfig(aggregation=aggregation, **common)


def _image_ids(dataset):
    paths = getattr(dataset, "image_paths", None)
    return list(paths) if paths is not None and len(paths) else None


def _log_report(logger, detector, prefix=""):
    if not logger:
        return
    report = detector.report_
    logger.log_param(f"{prefix}num_tests", report["n_candidate_statistics"])
    logger.log_param(f"{prefix}Independent keys", report["selected"])
    logger.log_param(f"{prefix}n_calibration_images", report["n_calibration_images"])
    logger.log_param(f"{prefix}n_selection_images", report["n_selection_images"])
    bound = report["guarantees"].get("type_I_bound_without_shift")
    if bound is not None:
        logger.log_metric(f"{prefix}certified_type_I_bound", bound)
    sel = report.get("selection")
    if sel:
        logger.log_metric(f"{prefix}best_N", len(sel["selected"]))
        if sel["top_groups"]:
            top = sel["top_groups"][0]
            for key in ("rate", "binomial_pvalue", "ks_pvalue"):
                if key in top:
                    logger.log_metric(f"{prefix}selection_{key}", top[key])


def _results(detector, inference_histogram, return_logits):
    pvalues = detector.pvalues(inference_histogram)
    ensembled_pvalues = detector.aggregate(pvalues)
    n_tests = len(detector.selected_)
    if return_logits:
        return {'scores': 1 - ensembled_pvalues, 'pvalues': ensembled_pvalues, 'per_statistic_pvalues': pvalues,
                'n_tests': n_tests, 'detector': detector, 'report': detector.report_}
    predictions = detector.decide(ensembled_pvalues).astype(int).tolist()
    return {'scores': ensembled_pvalues, 'per_statistic_pvalues': pvalues, 'n_tests': n_tests,
            'predictions': predictions, 'detector': detector, 'report': detector.report_}


def main_multiple_patch_test(
    reference_dataset,
    inference_dataset,
    statistics,
    patch_sizes,
    batch_size=128,
    threshold=0.05,
    ensemble_test='minp',
    max_workers=128,
    num_data_workers=2,
    output_dir='logs',
    pkl_dir='pkls',
    return_logits=False,
    chi2_bins=10,
    cdf_bins=500,
    ks_pvalue_abs_threshold=0.25,
    test_type=TestType.BOTH,
    cremer_v_threshold=0.05,
    logger=None,
    seed=42,
    preferred_statistics=None,
    realstats_config=None,
    noise_seeding="per_batch",
    report_path=None,
):
    """Full RealStats run: compute all candidate statistics, select, calibrate, score.

    Parameters (v1 parameters keep their meaning)
    ----------
    realstats_config : RealStatsConfig, optional
        Statistical choices. If omitted, a v2 configuration is built from the v1 keyword
        arguments (``threshold`` -> ``alpha``, ``chi2_bins`` -> ``dependence_bins``, ...).
    noise_seeding : {"per_batch", "legacy"}
        Noise seeding of randomized statistics (see the module docstring).
    report_path : str, optional
        Where to write the JSON report of the detector.

    Returns
    -------
    dict
        ``scores`` (``1 - p`` with ``return_logits=True``, otherwise the aggregated p-values),
        ``n_tests``, ``predictions`` (without ``return_logits``), ``per_statistic_pvalues``,
        ``pvalues`` (aggregated, with ``return_logits``), ``detector`` and ``report``.
    """
    config = realstats_config or config_from_legacy_kwargs(
        threshold, ensemble_test, chi2_bins, cdf_bins, ks_pvalue_abs_threshold, cremer_v_threshold, test_type, seed, preferred_statistics
    )
    print(f"Running test with: \npatches sizes: {patch_sizes}\nstatistics: {statistics}")

    # Stage 1: statistics of all candidates on the real reference images.
    training_combinations = generate_combinations(patch_sizes, statistics)
    reference_histogram = patch_parallel_preprocess(
        reference_dataset, batch_size, training_combinations, max_workers, num_data_workers, pkl_dir=pkl_dir, seed=seed,
        noise_seeding=noise_seeding,
    )
    reference_histogram = compute_mean_std_dict(reference_histogram)
    reference_histogram = remove_nans_from_tests(reference_histogram)

    # Stage 2: split, select, calibrate and certify (realstats.RealStatsDetector).
    detector = RealStatsDetector(config).fit(reference_histogram, image_ids=_image_ids(reference_dataset))
    independent_keys_group = detector.selected_
    print(detector.format_report())
    _log_report(logger, detector)
    if logger and preferred_statistics:
        logger.log_param("preferred_statistics", preferred_statistics)
    if report_path:
        detector.to_json(report_path)

    # Stage 3: selected statistics on the images to test.
    independent_combinations = interpret_keys_to_combinations(independent_keys_group)
    inference_histogram = patch_parallel_preprocess(
        inference_dataset, batch_size, independent_combinations, max_workers, num_data_workers, pkl_dir=pkl_dir, seed=seed,
        noise_seeding=noise_seeding,
    )
    inference_histogram = compute_mean_std_dict(inference_histogram)
    inference_histogram = {k: inference_histogram[k] for k in independent_keys_group if k in inference_histogram}

    # Stage 4: two-sided p-values against the calibration ECDFs, aggregated into one score.
    return _results(detector, inference_histogram, return_logits)


def inference_multiple_patch_test(
    reference_dataset,
    inference_dataset,
    independent_statistics_keys_group,
    batch_size=128,
    threshold=0.05,
    ensemble_test='minp',
    max_workers=128,
    num_data_workers=2,
    output_dir='logs',
    pkl_dir='pkls',
    return_logits=False,
    cdf_bins=500,
    test_type=TestType.BOTH,
    logger=None,
    seed=42,
    reference_cache_suffix="",
    cache_suffix="",
    realstats_config=None,
    noise_seeding="per_batch",
    num_candidates=None,
    report_path=None,
):
    """Inference with a fixed group of statistics (no selection).

    The ECDFs are computed on the reference images that the configuration designates for
    calibration: with ``selection="split"`` (default) these are the same calibration images
    that ``pipeline.py`` used (the split is recomputed from the image paths), so the selection
    images are excluded; with ``selection="reuse"`` or ``"none"`` all reference images are used.

    Parameters (v1 parameters keep their meaning)
    ----------
    realstats_config : RealStatsConfig, optional
        Statistical choices (default: a v2 configuration built from the v1 arguments).
    noise_seeding : {"per_batch", "legacy"}
        Must match the run that computed the cached statistics.
    num_candidates : int, optional
        Number of candidates the group was selected from, if it was selected on these same
        reference images (``selection="reuse"``); used by the certificate.
    report_path : str, optional
        Where to write the JSON report.
    """
    config = realstats_config or config_from_legacy_kwargs(
        threshold, ensemble_test, cdf_bins=cdf_bins, test_type=test_type, seed=seed
    )
    print(f"[INFO] Running inference-only test with statistics={independent_statistics_keys_group}")

    independent_combinations = interpret_keys_to_combinations(independent_statistics_keys_group)
    if reference_dataset is None:
        raise ValueError("reference_dataset must be provided for inference")

    real_population_histogram = patch_parallel_preprocess(
        reference_dataset, batch_size, independent_combinations, max_workers, num_data_workers, pkl_dir=pkl_dir, seed=seed,
        cache_suffix=reference_cache_suffix, noise_seeding=noise_seeding,
    )
    real_population_histogram = compute_mean_std_dict(real_population_histogram)
    real_population_histogram = remove_nans_from_tests(real_population_histogram)
    selected = [k for k in independent_statistics_keys_group if k in real_population_histogram]
    dropped = [k for k in independent_statistics_keys_group if k not in real_population_histogram]
    if dropped:
        warnings.warn(f"statistics not available on the reference images (missing or NaN) and dropped: {dropped}")
    real_population_histogram = {k: real_population_histogram[k] for k in selected}
    if not selected:
        raise ValueError(
            "none of the --independent_keys could be computed on the reference images. Keys must have the form "
            "PatchProcessing_statistic=<statistic>_patch_size=<size>_seed=<seed>, name a registered statistic, and "
            "their patch size and seed must match --sample_size/--patch_divisors and --seed "
            f"(keys given: {list(independent_statistics_keys_group)})."
        )

    detector = RealStatsDetector(config).fit(
        real_population_histogram, image_ids=_image_ids(reference_dataset), selected=selected, n_candidates=num_candidates
    )
    print(detector.format_report())
    _log_report(logger, detector)
    if report_path:
        detector.to_json(report_path)

    inference_histogram = patch_parallel_preprocess(
        inference_dataset, batch_size, independent_combinations, max_workers, num_data_workers, pkl_dir=pkl_dir, seed=seed,
        cache_suffix=cache_suffix, noise_seeding=noise_seeding,
    )
    inference_histogram = compute_mean_std_dict(inference_histogram)
    inference_histogram = {key: inference_histogram[key] for key in selected if key in inference_histogram}

    return _results(detector, inference_histogram, return_logits)
