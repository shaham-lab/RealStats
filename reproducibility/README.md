# Reproducibility data

| File | Rows | Content |
|---|---|---|
| `reference_real_paths.csv` | 27,868 | real **reference** images (`path`, `dataset_name`) on which the statistics are calibrated |
| `test_real_paths.csv` | 65,028 | held-out **real** test images, from the same mixture of sources |
| `test_fake_paths.csv` | 94,725 | **fake** test images |
| `manifold_bias_criterion.csv` | 194,792 | per-image manifold-bias scores (`image_path`, `label`, `criterion`; Brokman et al., 2025) |

Image paths resolve to `data/RealStatsDataset/<dataset_name>/<path>`, which is also the
`image_path` key of `manifold_bias_criterion.csv`.

## Held-out calibration study

```bash
python reproducibility/heldout_calibration.py              # ~10 s on CPU
python reproducibility/heldout_calibration.py --json out.json
```

With one statistic there is no dependence error, so this study isolates the two remaining error
terms of the analysis:

* **ECDF error, no shift.** On all held-out real images (same mixture as the reference images) the
  false positive rate is 0.0497 at alpha = 0.05 (95% CI 0.0480-0.0514), 0.0101 at 0.01 and 0.0010
  at 0.001, within the finite-sample guarantee.
* **Shift.** On one source of real images at a time, the false positive rate at alpha = 0.05
  ranges from 0.016 (CRN, Deepfake) to 0.27 (LAION): calibration on the reference mixture is an
  average over sources.
* **Checking a domain.** 304 / 1,616 / 16,197 real images from a deployment domain certify its
  false positive rate to be at most 1.5 alpha at alpha = 0.05 / 0.01 / 0.001 (95% confidence),
  provided that at most a fraction alpha of them is flagged.

The script also reports the v1 400-bin histogram CDF next to the exact ECDF (the difference is
at most 0.0002 here). The real images of CNNSpot's IMLE test set are mostly those of its CRN test
set; the script flags this duplicate.
