# Changelog

## 2.0.0 — theory-backed statistical layer

The statistics, datasets, caches and command-line interface of v1 are unchanged; the
statistical layer is rebuilt on a finite-sample analysis of RealStats
([`docs/migration.md`](docs/migration.md)). `--legacy` reproduces v1 exactly
([`docs/migration.md`](docs/migration.md)).

### Added
- `inference.py` fails with an explicit message when none of `--independent_keys` matches the run
  (wrong `--seed`, patch size or statistic name); `patch_parallel_preprocess` now raises when a
  statistic fails to compute instead of silently dropping it.
- `realstats/`, a pure NumPy/SciPy package with the complete statistical layer:
  - `EmpiricalCDF`: exact ECDFs and two-sided p-values with random, conservative or plug-in
    tie handling, NaN propagation, and optional rank-based (conformal) p-values;
    `BinnedCDF` reproduces the v1 histogram CDF.
  - `aggregate`: numerically stable minimum-p, Bonferroni and clipped Stouffer aggregation, and
    exact replicas of the v1 rules.
  - `selection`: path-hash sample splitting, bias-corrected Cramér's V on p-values, maximal
    cliques including single statistics, and a level-specific binomial calibration check.
  - `guarantees`: the type-I bounds and reference-set sizes of the analysis (Theorems 1-3,
    Proposition 2) and a fast exact simulation of minimum-p.
  - `diagnostics`: Clopper-Pearson bounds, deployment-domain certificates, and the probit
    correlation that predicts Stouffer's inflation.
  - `RealStatsDetector`: split, select, calibrate, score and certify, with a JSON report.
- A run report (`<output_dir>/realstats_report.json`): selected statistics, certified type-I
  error, required and necessary reference-set sizes, false positive rate on held-out real images
  with exact confidence intervals, and warnings. Logged to MLflow.
- Command-line options `--legacy`, `--selection`, `--selection_fraction`, `--split_seed`, `--ecdf`,
  `--ties`, `--pvalue_kind`, `--calibration_check`, `--check_significance`,
  `--no_v_bias_correction`, `--stouffer_clip`, `--delta`, `--decision`, `--noise_seeding`,
  `--report_path` (`pipeline.py`, `inference.py`), `--num_candidates` (`inference.py`),
  `--latent_noise_csv` (`pipeline.py`), and `--ensemble_test bonferroni`.
- `reproducibility/heldout_calibration.py`: the real-image calibration study (pooled and
  per-source false positive rates, v1 binning, certification sizes) on CPU from the released CSVs.
- `examples/quickstart.py`, `docs/migration.md`.
- A test suite (unit tests, doctests, paper numbers, and bit-for-bit equivalence of `--legacy`
  with a frozen copy of v1).
- `scripts/reproduce_v1_hardcoded.sh`.

### Changed (defaults; each can be restored, see the migration guide)
- Statistics are selected on 30% of the reference images and calibrated on the other 70%.
- Exact ECDFs replace histogram CDFs; ties are broken at random; values outside the reference
  range get p = 0 in both tails.
- The calibration check tests the rejection rate at alpha on all selection images (v1: a KS test
  on 1,000 subsampled scores).
- Dependence is measured with the bias-corrected Cramér's V; failed tests count as dependent.
- Randomized statistics get fresh, reproducible noise per batch and statistic; their caches live
  in directories ending in `__noiseseed-v2`.
- `--ensemble_test` defaults to `minp` in `pipeline.py` and `inference.py`; Stouffer inputs are
  clipped at `1/(2n)`; images are rejected when score <= alpha.
- `stat_test.main_multiple_patch_test` and `inference_multiple_patch_test` default to
  `ensemble_test="minp"` and `test_type=TestType.BOTH`, accept `realstats_config`,
  `noise_seeding` and `report_path`, and also return the detector and its report.
- RIGID backbones are imported lazily; the registry is generated from a backbone table (same
  keys and parameters as v1).

### Fixed
- NaN statistics at inference were scored as p = 0 (flagged as fake); they now give NaN scores
  and are not flagged.
- Pairs whose chi-square test failed were treated as independent.
- Selection failed when no pair of statistics was independent, although a single statistic is a
  valid detector.
- `--ensemble_test stouffer` returned NaN for images with one p-value equal to 0 and another
  equal to 1.
- `LatentNoiseCriterion_original` could not be built from the statistics registry (missing CSV
  argument).
- Unknown statistic names raised an unhelpful `TypeError`.
