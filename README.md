# RealStats: Real-Only Statistical Framework for Fake Image Detection (AISTATS 2026 Spotlight)

Authors: [Haim Zisman](https://www.linkedin.com/in/haim-zisman/), [Uri Shaham](https://www.linkedin.com/in/urishaham/)

>As generative models continue to evolve, detecting AI-generated images remains a critical challenge. Although effective detection methods exist, they often lack formal interpretability and may rely on implicit assumptions about fake content, potentially limiting their robustness to distributional shifts.
In this work, we introduce a rigorous, statistically grounded framework for fake-image detection that produces a probability score interpretable with respect to the real-image population. Our method leverages the strengths of multiple existing detectors by combining strong training-free statistics. We compute p-values over a range of test statistics and aggregate them using classical statistical ensembling to assess alignment with a unified real-image distribution.
This framework is generic, flexible, and training-free, making it well suited for robust fake-image detection across diverse and evolving settings.

<div align="center">

<a href="https://shaham-lab.github.io/RealStats/">
  <img src="https://img.shields.io/static/v1?label=Project&message=Website&color=9a031e" height="20.5">
</a>
<a href="https://arxiv.org/abs/2601.18900">
  <img src="https://img.shields.io/static/v1?label=Paper&message=arXiv&color=fb5607" height="20.5">
</a>

<br>

<em>Rigorous statistics • Adaptable detector design • Interpretable p-values • Certified calibration</em>

</div>

---

## What's new in v2

The statistical layer of RealStats, everything after the statistics are computed, has been
rebuilt on a finite-sample analysis of the method. The
statistics, datasets, caches and commands are unchanged.

- 🎯 **Certified calibration.** Each run reports a finite-sample bound on its false positive rate
  that holds under *any* dependence among the selected statistics, plus the number of reference
  images the bound needs and the number any guarantee needs.
- 🧪 **Exact empirical p-values.** Exact ECDFs instead of histograms, random tie-breaking, and
  NaN-safe scoring.
- ✂️ **Selection that does not spoil calibration.** Statistics are selected on one part of the real
  reference images and calibrated on the other.
- 📏 **A calibration check at the level you use.** Candidate groups are kept only if their
  rejection rate at $\alpha$ is not significantly above $\alpha$, measured on all selection images.
- 🎲 **Fresh noise per image and statistic** for randomized (RIGID) statistics.
- 🔍 **Deployment checks.** The false positive rate on held-out real images, with exact confidence
  intervals, and how many real images certify a new domain.
- ♻️ **Bit-for-bit reproduction of v1** with `--legacy`, verified by the test suite.

See [`docs/migration.md`](docs/migration.md) for every change and the flag that restores the v1
behaviour, and [`CHANGELOG.md`](CHANGELOG.md).

---

## Overview

Modern fake-image detectors often rely on synthetic training data. RealStats instead computes a
statistically grounded probability by evaluating each image against a reference distribution
derived only from real imagery.

**Core goals**

- **Interpretability:** outputs are calibrated *p*-values with clear statistical meaning.
- **Adaptability:** detectors rely only on real-image distributions, allowing quick integration of
  new statistics: any scalar detector that can be computed on real imagery can be plugged in,
  ECDF-modeled, and aggregated.
- **Certified validity (v2):** the false positive rate is bounded in finite samples, and every
  remaining source of error is reported and can be checked.

---

## How RealStats decides

```mermaid
flowchart LR
    R["Real reference images"] --> S{"split by<br/>path hash"}
    S -->|"30%"| SEL["Selection images:<br/>two-sided p-values,<br/>dependence screening,<br/>level check"]
    S -->|"70%"| CAL["Calibration images:<br/>exact ECDFs of the<br/>selected statistics"]
    SEL -->|"K of M statistics"| CAL
    T["Test image"] --> P["p-values p̂₁ … p̂ₖ"]
    CAL --> P
    P --> A["Aggregate<br/>minimum-p (default)<br/>or Stouffer"]
    A --> D{"score ≤ α ?"}
    D -->|yes| F["fake"]
    D -->|no| RR["real"]
    CAL -.-> C["Certificate:<br/>FPR ≤ ᾱ + Kρₙ<br/>under any dependence"]
```

For each selected statistic $s_j$, the two-sided empirical p-value of an image $x$ is
$\hat p_j(x)=2\min\{\hat F_j(s_j(x)),\,1-\hat F_j(s_j(x))\}$, where $\hat F_j$ is the ECDF of $s_j$
on the calibration images. Minimum-$p$ declares an image fake when
$1-(1-\min_j\hat p_j)^K\le\alpha$, that is, when the image is atypical under at least one statistic.

---

## Architecture at a Glance

**Two-phase workflow**
1. **Null distribution modeling:** compute statistics on real images, select an
   independence-respecting subset (on selection images), and fit empirical CDFs (on calibration
   images).
2. **Inference:** reuse the ECDFs to map each new image into per-statistic *p*-values and
   aggregate them (min-*p* or Stouffer).

### Null Distribution Modeling Phase
<p align="center">
  <img src="figures/calibration.png" width="90%" alt="Null distribution modeling phase illustration"/>
</p>

This phase estimates the empirical cumulative distribution functions (ECDFs) for each statistic
on real data, forming the foundation for the interpretability of RealStats.

### Inference Phase
<p align="center">
  <img src="figures/inference.png" width="90%" alt="Inference phase illustration"/>
</p>

During inference, each image is evaluated against the modeled ECDFs, producing per-statistic
*p*-values that are combined into a unified decision metric.

---

## Installation

Tested with **Python 3.10**.

```bash
# Using venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Using Conda
conda create -n realstats python=3.10 -y
conda activate realstats
pip install -r requirements.txt
```

GPU acceleration is recommended, as the detectors rely on large vision encoders. The statistical
layer (`realstats/`), its tests and the reproducibility script run on CPU with
`pip install -r requirements-dev.txt` (NumPy, SciPy, NetworkX, pandas, pytest).

---

## Datasets

RealStats expects CSV manifest files enumerating both real and synthetic images.

### Default layout
```
RealStats/
└── data/
    └── RealStatsDataset/
        ├── reference_real_paths.csv
        ├── test_real_paths.csv
        └── test_fake_paths.csv
```
Each CSV has the columns `dataset_name` and `path`, allowing the loader to stitch relative paths
into absolute locations.

### Selecting generators
- Use the `DatasetType` enum to target a single generator family or evaluate across all benchmarks.
- Fake images are filtered per-generator at runtime so you can mix datasets without changing the CSVs.

For custom datasets, create additional CSVs (or add generators) and point the `DatasetType` entry
to the appropriate directory.

### References and Links
Below are the sources for the datasets used in our evaluation:

**Real-image datasets**
- **LSUN, FFHQ, ImageNet** - https://github.com/grip-unina/ClipBased-SyntheticImageDetection/tree/main/data
- **MS-COCO (2017, Train Val and Test)** - https://cocodataset.org/#download
- **LAION** - https://github.com/WisconsinAIVision/UniversalFakeDetect

**Synthetic / generative datasets**
- **CNNSpot** (Wang et al. 2020) - https://github.com/peterwang512/CNNDetection
- **Universal Fake Detect - diffusion_datasets** (Ojha et al. 2023) - https://github.com/WisconsinAIVision/UniversalFakeDetect
- **GenImage** (Zhu et al. 2023) - https://github.com/GenImage-Dataset/GenImage
- **Synthbuster** (Bammey 2024) + **LDM** (Cozzolino 23) - https://github.com/grip-unina/ClipBased-SyntheticImageDetection/tree/main/data
- **Stable Diffusion Face Dataset** - https://github.com/tobecwb/stable-diffusion-face-dataset

These links provide the original sources for the datasets referenced in the RealStats paper.

---

## Running the Pipeline

The main entry point is [`pipeline.py`](pipeline.py), which handles both null-distribution
modeling and inference:

```bash
python pipeline.py \
    --batch_size 32 \
    --sample_size 512 \
    --threshold 0.05 \
    --num_samples_per_class -1 \
    --num_data_workers 3 \
    --max_workers 3 \
    --gpu "0" \
    --statistics RIGID.DINO.05 RIGID.DINO.10 RIGID.DINOV3.VITS16.05 RIGID.DINOV3.VITS16.10 RIGID.CLIPOPENAI.05 RIGID.CLIPOPENAI.10 RIGID.CONVNEXT.05 RIGID.CONVNEXT.10 \
    --ensemble_test minp \
    --patch_divisors 0 \
    --chi2_bins 15 \
    --dataset_type ALL \
    --pkls_dir pkls/ \
    --cremer_v_threshold 0.07 \
    --preferred_statistics RIGID.DINO.05 RIGID.CLIPOPENAI.05 RIGID.DINO.10 RIGID.CLIPOPENAI.10
```

You can also simply run the hard-coded script `scripts/run_pipeline_hardcoded.sh`; for inference
only, `scripts/run_inference_hardcoded.sh`.

### What a run reports

Besides AUC and AP, every run prints a report like the one below and saves it as JSON
(`<output_dir>/realstats_report.json`, also logged to MLflow):

```text
RealStats detector
  aggregation        minp   alpha = 0.05
  reference images   27868 (selection 8391, calibration 19477, mode 'split')
  statistics         4 selected of 8
                     - PatchProcessing_statistic=RIGID.CLIPOPENAI.05_patch_size=512_seed=38
                     - ...
  certified FPR      <= 0.0716 without shift (probability >= 0.95 over the calibration images; any dependence)
  reference size     needed 13984 for excess alpha/2; necessary 166
  held-out real images FPR 0.0502 [0.0485, 0.0519] on 65028 images; <= 0.0516 with 95% confidence
```

*(Illustrative numbers.)* The **certified FPR** holds for real images distributed like the
reference images, whatever the dependence among the statistics. The **held-out** line measures
the same rate directly; use real images from *your* deployment domain for it (see below).

### Statistical options

All v1 flags keep their meaning. The statistical layer is controlled by:

| Flag | Default | Meaning |
|---|---|---|
| `--ensemble_test` | `minp` | `minp` (valid under any dependence), `bonferroni`, `stouffer` / `manual-stouffer` (clipped; needs nearly independent statistics) |
| `--threshold` | `0.05` | significance level $\alpha$; an image is fake when its score is $\le\alpha$ |
| `--selection` | `split` | `split`: select on part of the reference images, calibrate on the rest; `reuse`: v1; `none`: no screening |
| `--selection_fraction` | `0.3` | share of reference images used for selection |
| `--split_seed` | `0` | seed of the path-hash split (pipeline and inference must agree) |
| `--ecdf` | `exact` | `exact` ECDF or v1 histogram (`binned`, with `--cdf_bins`) |
| `--ties` | `randomize` | `randomize`, `conservative` or v1 `plugin` |
| `--pvalue_kind` | `ecdf` | plug-in ECDF p-values, or rank-based `conformal` ones |
| `--calibration_check` | `level` | binomial test at $\alpha$ on the selection images; `ks` is the v1 check |
| `--check_significance` | `0.05` | significance of the level check |
| `--chi2_bins`, `--cremer_v_threshold` | `10`, `0.05` | dependence screening of p-values (bias-corrected Cramér's V; `--no_v_bias_correction` for v1) |
| `--stouffer_clip` | `auto` | clipping $c$ of Stouffer inputs; `auto` is $1/(2n)$ |
| `--delta` | `0.05` | the certificate holds with probability $\ge 1-\delta$ |
| `--decision` | `le` | reject when score $\le\alpha$ (`lt`: v1's $<$) |
| `--noise_seeding` | `per_batch` | fresh, reproducible noise per batch and statistic; `legacy` reuses v1 caches |
| `--legacy` | off | reproduce v1 exactly (statistical layer and noise seeding) |
| `--report_path` | `<output_dir>/realstats_report.json` | where to write the report |

**Tips**
- Use `CUDA_VISIBLE_DEVICES` (or the `--gpu` flag) to pin the job to specific GPUs.
- Statistics are cached as `.npy` files per image in the `pkls` dir so subsequent runs reuse
  precomputed values. v2 statistics with per-batch noise are cached in directories ending in
  `__noiseseed-v2`; add `--noise_seeding legacy` to reuse v1 caches instead of recomputing.
- MLflow logs AUC/AP, the held-out false positive rate, the certified bound, ROC curves and the
  JSON report to `outputs/` by default.

---

## Using the statistical layer from Python

The [`realstats`](realstats) package needs only NumPy, SciPy and NetworkX. It works on statistic
*values*, so it can be used with any detector.

```python
from realstats import RealStatsConfig, RealStatsDetector

# reference_stats: {statistic name: values on n real reference images}
det = RealStatsDetector(RealStatsConfig(alpha=0.05, aggregation="minp"))
det.fit(reference_stats, image_ids=reference_paths)

scores = det.score(test_stats)          # aggregated p-values (small = fake)
is_fake = det.predict(test_stats)       # score <= alpha
print(det.format_report())              # selection, certificate, warnings

det.evaluate_real(domain_real_stats, name="my deployment domain")   # FPR with exact CIs
```

Planning a reference set:

```python
from realstats import guarantees as G

G.theorem2_fpr_bound(n=27_868, K=4, alpha=0.05, delta=0.05)        # certified FPR (no shift)
G.theorem2_required_n(K=10, alpha=0.01, delta=0.05, eta=0.005)      # images for an excess eta
G.theorem3_necessary_n(K=10, r=0.015, delta=0.05)                   # images ANY guarantee needs
```

`python examples/quickstart.py` walks through fitting, certification, power, minimum-$p$ versus
Stouffer under dependence, and planning, on synthetic statistics in a few seconds.

---

## What is guaranteed

With probability at least $1-\delta$ over the calibration images, minimum-$p$ RealStats with $K$
selected statistics and $n$ calibration images has false positive rate

$$
\mathrm{FPR}\ \le\ \underbrace{-\log(1-\alpha)}_{\alpha+O(\alpha^2)}\ +\ \underbrace{2\sqrt{K\bar\alpha L_\delta/n}+4KL_\delta/n}_{\text{ECDF error}}\ +\ \underbrace{\gamma_{\rm shift}}_{\text{real-distribution shift}},\qquad L_\delta=\log\frac{4K}{\delta},
$$

**under any dependence among the statistics**, and detects every fake image that is atypical under
at least one statistic. The required reference set grows linearly in $K/\alpha$, which is the best
possible order. Stouffer aggregation has no comparable guarantee: positive correlation among its
p-values inflates its false positive rate (0.086 instead of 0.05 for $K=10$ statistics with average
correlation 0.05).

| $K$ ($\alpha=\delta=0.05$, excess $\alpha/2$) | uniform analysis | tail-sensitive (v2 certificate) | necessary |
|---|---|---|---|
| 5 | 423,866 | 18,156 | 198 |
| 10 | 1,917,269 | 40,512 | 352 |
| 20 | 8,556,304 | 89,424 | 642 |

---

## Checking a deployment domain

The guarantee is relative to the reference images. On the real images released with RealStats, a
statistic calibrated on the reference mixture has false positive rate 0.0497 at $\alpha=0.05$ on
held-out images from the same mixture, but between **0.016 and 0.27** on individual sources (LAION:
0.27). Shift only matters through the rejection rate, so checking a domain is cheap:

```python
from realstats.diagnostics import fpr_upper_bound, images_to_certify

images_to_certify(alpha=0.05)        # 304: if at most 5% of 304 domain images are flagged ...
fpr_upper_bound(k=15, n=304)         # ... the domain's FPR is <= 0.075 with 95% confidence
```

`python reproducibility/heldout_calibration.py` reproduces these numbers from the CSVs in
[`reproducibility/`](reproducibility) on CPU in seconds.

---

## Reproducing Paper Results
1. **Prepare real-only reference sets** using the provided CSV manifests (or your own) so ECDFs
   are fit without synthetic leakage. The `reproducibility/` directory includes the original
   splits used in the paper, together with the raw scores from the ManifoldBias method evaluated
   on this data.
2. **Calibrate statistics** by running the pipeline once per dataset configuration. This builds
   the cache of real statistics in `pkls/`.
3. **Evaluate generators** with `--ensemble_test minp` (paper default) or
   `--ensemble_test stouffer` for robustness to distributed evidence.
4. **Exact AISTATS 2026 numbers:** add `--legacy` (or run `scripts/reproduce_v1_hardcoded.sh`),
   which restores the v1 statistical layer and noise seeding and reuses the v1 caches.

For the full 160K-image benchmark reported in the manuscript, iterate over the provided
`DatasetType` entries (CNNSpot, Universal Fake Detect, GenImage, SynthBuster, Stable Diffusion
Faces) and aggregate metrics.

---

## Extending RealStats
Want to plug in a new statistic? Follow these steps:

1. **Implement the detector** under `processing/`, exposing a `preprocess(images)` method that
   returns per-image scalars. If it is randomized, draw its noise from the global torch generator
   (e.g. `torch.randn_like`) so that per-batch noise seeding applies.
2. **Register it** in [`statistics_factory.py`](statistics_factory.py) with a descriptive key
   (e.g., `MYNEWSTAT.05`).
3. **Recalibrate ECDFs** by rerunning `pipeline.py` so the new statistic is cached on the
   reference dataset.
4. **Update preferred statistics** via `--preferred_statistics` if you want the clique selection
   to favor your detector during independence pruning.

- Note: if the statistic is already known to be independent with respect to the clique, you can
  skip steps 3 and 4 and run `inference.py` directly, specifying both the clique statistics and
  the additional statistic (with minimum-$p$, the guarantee does not even require independence).

---

## Repository map

| Path | Purpose |
|------|---------|
| [`realstats/`](realstats) | **Statistical layer (v2):** ECDFs and p-values, aggregation, selection, guarantees, diagnostics, `RealStatsDetector`. Pure NumPy/SciPy. |
| [`stat_test.py`](stat_test.py) | Computes and caches statistics (with per-batch noise seeding), then hands them to `RealStatsDetector`. |
| [`pipeline.py`](pipeline.py) | End-to-end CLI: statistics, selection, calibration, evaluation, report, MLflow logging. |
| [`inference.py`](inference.py) | CLI for a fixed group of statistics (no selection). |
| [`cli_options.py`](cli_options.py) | The statistical flags shared by both CLIs, and `--legacy`. |
| [`statistics_factory.py`](statistics_factory.py) | Registry of statistic backbones (DINO, CLIP, BEiT, ConvNeXt, etc.) and their perturbation levels. |
| [`processing/`](processing) | Concrete implementations for RIGID-style perturbation statistics and manifold curvature features. |
| [`datasets_factory.py`](datasets_factory.py), [`data_utils.py`](data_utils.py) | Dataset wiring, generator-specific splits, JPEG corruption transforms and patch extraction. |
| [`utils.py`](utils.py) | Seeding and dataset helpers; the v1 statistical functions, kept for compatibility. |
| [`docs/migration.md`](docs/migration.md) | Every change from v1, and how to restore it. |
| [`reproducibility/`](reproducibility) | Released splits and manifold-bias scores; `heldout_calibration.py` reproduces the real-data calibration study. |
| [`examples/quickstart.py`](examples/quickstart.py) | A tour of the statistical layer on synthetic statistics. |
| [`tests/`](tests) | Unit tests, paper numbers, and bit-for-bit equivalence of `--legacy` with v1. |

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # unit tests + doctests, about 10 seconds, no GPU
```

The suite checks every number quoted in this README, the calibration of
the detector on synthetic data, the wiring of `stat_test.py`, and that `--legacy` reproduces the
frozen v1 implementation ([`tests/v1_reference.py`](tests/v1_reference.py)) exactly.

---

## 📚 BibTeX
```bibtex
@article{zisman2026realstats,
  title={RealStats: A Real-Only Statistical Framework for Fake Image Detection},
  author={Zisman, Haim and Shaham, Uri},
  journal={arXiv preprint arXiv:2601.18900},
  year={2026}
}
```

---

## 📄 License
This repository is released for research purposes only.
Please consult the paper’s supplementary material for dataset licensing details, and ensure
compliance with the original dataset terms when reproducing results.

For questions or collaboration requests, feel free to open an issue.

---

<p align="center">Made with ❤️ for interpretable, reliable fake-image detection.</p>
