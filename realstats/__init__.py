"""RealStats statistical core.

Everything that happens *after* the scalar statistics have been computed lives in this
package, in plain NumPy/SciPy, so it can be tested and reused without a GPU:

================  ===========================================================================
``config``        :class:`RealStatsConfig`, all statistical choices with theory-backed defaults
``ecdf``          exact empirical CDFs and two-sided empirical p-values (ties handled)
``aggregation``   minimum-p (Sidak), Bonferroni and clipped Stouffer aggregation
``selection``     sample splitting, dependence screening, group search, calibration checks
``guarantees``    finite-sample type-I bounds and reference-set sizes (Theorems 1-3)
``diagnostics``   Clopper-Pearson bounds, deployment certificates, dependence diagnostics
``detector``      :class:`RealStatsDetector`: fit -> select -> calibrate -> score -> report
``legacy``        exact replicas of the v1 (AISTATS 2026) behaviour, for reproducibility
================  ===========================================================================

Quick start::

    from realstats import RealStatsConfig, RealStatsDetector

    det = RealStatsDetector(RealStatsConfig(alpha=0.05)).fit(reference_stats, image_ids=paths)
    is_fake = det.predict(test_stats)
    print(det.format_report())

Each choice is documented in :class:`RealStatsConfig`.
"""
from . import diagnostics, guarantees, selection
from .aggregation import aggregate, minp_threshold, reject
from .config import FLOAT32_EPS, RealStatsConfig
from .detector import RealStatsDetector
from .ecdf import BinnedCDF, EmpiricalCDF, two_sided_pvalues
from .selection import SelectionError

__version__ = "2.0.0"

__all__ = [
    "RealStatsConfig",
    "RealStatsDetector",
    "EmpiricalCDF",
    "BinnedCDF",
    "two_sided_pvalues",
    "aggregate",
    "minp_threshold",
    "reject",
    "SelectionError",
    "FLOAT32_EPS",
    "guarantees",
    "diagnostics",
    "selection",
    "__version__",
]
