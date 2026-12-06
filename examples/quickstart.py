"""A five-minute tour of the RealStats statistical layer, on synthetic statistics (CPU, ~10 s).

Run from the repository root:

    python examples/quickstart.py

In the real pipeline the statistics come from ``stat_test.py`` (RIGID, manifold bias, ...).
Here we simulate eight candidate statistics on real images, two of which are near-duplicates
and two of which share a common noise source, and fake images that are atypical under one
statistic only. The script shows

1. fitting a detector: split -> select -> calibrate -> certify;
2. the false positive rate on fresh real images, against the certificate;
3. power against fakes that only one statistic can see;
4. why minimum-p is the default: Stouffer under correlated statistics;
5. planning: how many reference images a target guarantee needs.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realstats import RealStatsConfig, RealStatsDetector  # noqa: E402
from realstats import guarantees as G  # noqa: E402

rng = np.random.default_rng(2026)
NAMES = [f"RIGID.MODEL{j}.05" for j in range(8)]


def simulate(n, fake=False):
    """Eight statistics on n images (real, or fake with an anomaly in statistic 5)."""
    z = rng.standard_normal((n, 8))
    z[:, 1] = 0.97 * z[:, 0] + 0.25 * z[:, 1]           # near-duplicate of statistic 0
    shared = rng.standard_normal(n)
    z[:, 6] = 0.6 * z[:, 6] + 0.8 * shared                # statistics 6 and 7 share a noise source
    z[:, 7] = 0.6 * z[:, 7] + 0.8 * shared
    if fake:
        z[:, 5] += rng.choice([-4.0, 4.0], size=n)        # two-sided: fakes deviate either way
    return {name: z[:, j] for j, name in enumerate(NAMES)}


# --------------------------------------------------------------------------- 1. fit
reference = simulate(30_000)
paths = [f"data/reference/{i:06d}.png" for i in range(30_000)]
detector = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(reference, image_ids=paths)
print(detector.format_report(), "\n")

# --------------------------------------------------------------------------- 2. type-I error
check = detector.evaluate_real(simulate(200_000), name="fresh real images")
print(f"False positive rate on fresh real images: {check['fpr']:.4f} "
      f"(95% CI {check['ci_low']:.4f}-{check['ci_high']:.4f}); "
      f"certified bound {detector.report_['guarantees']['type_I_bound_without_shift']:.4f}\n")

# --------------------------------------------------------------------------- 3. power
power = detector.predict(simulate(20_000, fake=True)).mean()
print(f"Power against fakes that only one statistic sees: {power:.3f}\n")

# --------------------------------------------------------------------------- 4. min-p vs Stouffer
print("Using all eight statistics without screening (selection='none'):")
for aggregation in ("minp", "stouffer"):
    cfg = RealStatsConfig(alpha=0.05, aggregation=aggregation, selection="none")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = RealStatsDetector(cfg).fit(reference)
    fpr = det.predict(simulate(200_000)).mean()
    print(f"  {aggregation:<9} false positive rate {fpr:.4f} at alpha = 0.05")
print("  Minimum-p stays at or below alpha under any dependence; Stouffer is inflated by the")
print("  correlated pairs, which is why its statistics must be screened for independence.\n")

# --------------------------------------------------------------------------- 5. planning
alpha, delta, K = 0.01, 0.05, 6
need = G.theorem2_required_n(K, alpha, delta, eta=alpha / 2)
floor = G.theorem3_necessary_n(K, G.alpha_bar(alpha) + alpha / 2, delta)
print(f"To certify a type-I error of at most {G.alpha_bar(alpha) + alpha / 2:.4f} at alpha = {alpha} with K = {K}:")
print(f"  {need:,} calibration images suffice (Theorem 2), and at least {floor:,} are necessary (Theorem 3).")
