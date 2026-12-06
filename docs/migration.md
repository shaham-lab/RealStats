# Migrating from v1 (AISTATS 2026 release) to v2

v2 keeps the statistics, datasets, caching and command-line interface of v1. What changes is the
statistical layer, everything after the statistics have been computed, which now lives in the
`realstats/` package and follows a finite-sample analysis of the method.

## TL;DR

* **Same commands.** `pipeline.py` and `inference.py` accept every v1 flag.
* **Better defaults.** Exact ECDFs, random tie-breaking, selection on a held-out part of the
  reference images, a level-specific calibration check, fresh per-batch noise for randomized
  statistics, and minimum-$p$ as the default aggregation.
* **More output.** Every run prints and saves a report (`<output_dir>/realstats_report.json`): the
  selected statistics, the certified type-I error, the reference-set sizes the theory requires,
  the false positive rate on held-out real images with a confidence interval, and warnings.
* **Exact reproduction.** `--legacy` reproduces the v1 statistical layer bit for bit (checked in
  `tests/test_legacy_equivalence.py`) and reuses the v1 statistic caches.

## What changed, and why

| Stage | v1 | v2 default | Why | Flag to restore v1 |
|---|---|---|---|---|
| Selection vs. calibration images | same images | 30% of the reference images select, 70% calibrate (split by a hash of the path) | the guarantees need the ECDF images to be independent of the selection; v2 also gives a tighter certificate | `--selection reuse` |
| ECDF | histogram with `--cdf_bins` bins, value at the right bin edge | exact ECDF (binary search) | binning is anti-conservative in the right tail and asymmetric outside the reference range | `--ecdf binned` |
| Ties | plug-in formula (ties count toward the left tail) | random tie-breaking | restores the continuous-statistic behaviour assumed by the theory | `--ties plugin` |
| Values outside the reference range | left tail: mass of the first bin; right tail: 0 | 0 in both tails | symmetric and exact | `--ecdf binned` |
| NaN statistics at inference | p-value 0, i.e. flagged as fake | NaN score, not flagged, warning | a failed statistic is not evidence of a fake | — |
| Dependence measure | uncorrected Cramér's V; failed tests count as **independent** | bias-corrected V; failed tests count as dependent | the uncorrected V grows as the selection set shrinks; a failed test is not evidence of independence | `--no_v_bias_correction` (and `--legacy` for the failure rule) |
| Candidate groups | maximal cliques of statistics with at least one independent partner; fails if no pair is independent | all maximal cliques, single statistics included | a single good statistic is a valid detector | `--legacy` |
| Calibration check | KS test on 1,000 subsampled scores; p-value must lie in `0.5 ± --ks_pvalue_abs_threshold` (rejects groups that look *too* uniform) | one-sided exact binomial test that the rejection rate **at alpha** is not above alpha, on all selection images | targets the dependence error at the level actually used, with full power | `--calibration_check ks` |
| Tie-break between equally good groups | order of `networkx.find_cliques` | more preferred statistics, then larger, then less dependent | deterministic and meaningful | `--legacy` |
| Aggregation default (`pipeline.py`, `inference.py`) | `manual-stouffer` | `minp` | minimum-$p$ is valid under any dependence | `--ensemble_test manual-stouffer` |
| Stouffer clipping | `float32` epsilon | `1/(2n)` (`--stouffer_clip auto`) | half the resolution of an empirical p-value; either choice costs at most `2Kc` of calibration | `--stouffer_clip 1.1920929e-07` |
| `--ensemble_test stouffer` | SciPy without clipping (NaN if one p-value is 0 and another 1) | clipped, same as `manual-stouffer` | no NaN | `--legacy` |
| Decision rule | `score < alpha` | `score <= alpha` | the rule analysed by the theory | `--decision lt` |
| Noise of randomized statistics | the same seed for every statistic and dataset: the *i*-th reference and test images share noise, and all statistics share it | re-seeded per batch from a hash of statistic, patch size, seed and paths | the noise must be fresh per image and statistic | `--noise_seeding legacy` |
| Statistic caches | `<pkls_dir>/PatchProcessing_..._seed=S/` | `<pkls_dir>/PatchProcessing_..._seed=S__noiseseed-v2/` | new noise means new values; v1 and v2 caches are never mixed | `--noise_seeding legacy` |
| Unknown statistic name | `TypeError: 'NoneType' object is not callable` | `KeyError` listing the registered statistics | clearer error | — |
| `LatentNoiseCriterion_original` | registry called the class without its required CSV path | CSV from `--latent_noise_csv`, the environment variable, or `reproducibility/manifold_bias_criterion.csv` | the statistic can be used from `pipeline.py` | — |

## Recomputing statistics

The new noise seeding changes the values of randomized (RIGID) statistics, so a first v2 run
recomputes them into new cache directories. To avoid recomputation, add `--noise_seeding legacy`:
the statistical improvements above still apply. Path-based statistics such as the manifold-bias
criterion are unaffected by noise seeding.

## Reproducing published numbers

```bash
# the exact v1 behaviour, including noise seeding and caches
bash scripts/reproduce_v1_hardcoded.sh          # = run_pipeline_hardcoded.sh + --legacy
```

## Python API

The functions of `stat_test.py` keep their names and v1 keyword arguments, with three additions:
`realstats_config` (a `RealStatsConfig`), `noise_seeding`, and `report_path`. Two defaults
changed: `ensemble_test` is now `"minp"` and `test_type` is now `TestType.BOTH` (two-sided, as
everywhere in RealStats). The result dictionaries contain the v1 keys plus `detector`, `report`,
`per_statistic_pvalues` and, with `return_logits=True`, `pvalues` (aggregated p-values; `scores`
remains `1 - pvalues`).

The v1 functions in `utils.py` (`compute_cdf`, `perform_ensemble_testing`, the clique search) are
unchanged and still importable, but the pipeline no longer uses them.

```python
from realstats import RealStatsConfig, RealStatsDetector

det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(reference_stats, image_ids=paths)
scores = det.score(test_stats)               # aggregated p-values
v1_det = RealStatsDetector(RealStatsConfig.legacy("minp", cdf_bins=400)).fit(reference_stats)
```
