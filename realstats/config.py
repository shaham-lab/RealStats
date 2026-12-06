"""Configuration of the statistical layer of RealStats.

Everything that is decided *after* the scalar statistics have been computed -- how the
reference images are split, how p-values are computed, how statistics are selected, how they
are aggregated, and how the result is certified -- is controlled by one immutable
:class:`RealStatsConfig`.

The defaults implement the recommendations of the finite-sample analysis.
:meth:`RealStatsConfig.legacy` reproduces the behaviour of the original
(AISTATS 2026) release exactly, so that published numbers can be regenerated.

Example
-------
>>> from realstats import RealStatsConfig
>>> cfg = RealStatsConfig(alpha=0.01, aggregation="minp")
>>> cfg.selection, cfg.ecdf, cfg.ties
('split', 'exact', 'randomize')
>>> RealStatsConfig.legacy().ecdf
'binned'
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Tuple, Union

import numpy as np

#: Machine epsilon of float32. The v1 code clipped p-values to [eps, 1 - eps] before
#: Stouffer aggregation; ``RealStatsConfig.legacy()`` keeps this value.
FLOAT32_EPS: float = float(np.finfo(np.float32).eps)

AGGREGATIONS = ("minp", "bonferroni", "stouffer", "v1-minp", "v1-stouffer", "v1-manual-stouffer")
ECDF_KINDS = ("exact", "binned")
TIE_POLICIES = ("randomize", "conservative", "plugin")
PVALUE_KINDS = ("ecdf", "conformal")
TAILS = ("two-sided", "left", "right")
SELECTION_MODES = ("split", "reuse", "none")
CALIBRATION_CHECKS = ("level", "ks", "none")
DECISION_RULES = ("le", "lt")


@dataclass(frozen=True)
class RealStatsConfig:
    """All choices of the statistical layer, with theory-backed defaults.

    Decision
    --------
    alpha : float
        Significance level: an image is declared fake when its score is at most ``alpha``.
    aggregation : str
        ``"minp"`` (default; Sidak-corrected minimum p-value), ``"bonferroni"``
        (``min(1, K min_j p_j)``) or ``"stouffer"`` (clipped). The ``"v1-*"`` values are exact
        replicas of the v1 implementations (``"v1-stouffer"`` calls SciPy without clipping).
        Minimum-p is the safe default: its type-I error is controlled under *any* dependence
        among the statistics, whereas Stouffer is inflated by positive correlation.
    stouffer_clip : "auto" or float
        Inputs of Stouffer's rule are clipped to ``[c, 1 - c]``. ``"auto"`` uses
        ``c = 1 / (2 n)``, half the resolution of an empirical p-value computed from ``n``
        reference images; clipping costs at most ``2 K c`` of calibration for independent
        statistics.
    tail : str
        ``"two-sided"`` (default), ``"left"`` or ``"right"``.
    decision : str
        ``"le"`` rejects when ``score <= alpha`` (the rule analysed by the theory);
        ``"lt"`` rejects when ``score < alpha`` (v1).

    Empirical p-values
    ------------------
    ecdf : str
        ``"exact"`` (default) uses the exact empirical CDF; ``"binned"`` uses the v1 histogram
        CDF with ``cdf_bins`` bins, which is slightly anti-conservative in the right tail.
    cdf_bins : int
        Number of histogram bins, only used with ``ecdf="binned"``.
    ties : str
        How a test value that equals reference values is ranked: ``"randomize"`` (default;
        uniformly at random among the tied values, which restores the continuous-statistic
        behaviour assumed by the theory), ``"conservative"`` (ties count against rejection in
        both tails) or ``"plugin"`` (the textbook formula, v1).
    pvalue : str
        ``"ecdf"`` (default; the plug-in p-value analysed by the theory) or ``"conformal"``
        (rank-based ``(1 + #) / (n + 1)``, valid on average over the reference set but never
        below ``2 / (n + 1)``).

    Selection of the statistics
    ---------------------------
    selection : str
        ``"split"`` (default): select the statistics on a random part of the real reference
        images and compute the ECDFs on the rest, so that the ECDF images are independent of
        the selection (the sample-splitting assumption of the theory). ``"reuse"`` (v1):
        select and calibrate on the same images; the minimum-p certificate then pays a union
        bound over all candidates, and Stouffer's uniformity check is optimistic.
        ``"none"``: use all candidate statistics without screening.
    selection_fraction : float
        Fraction of the reference images used for selection with ``selection="split"``.
    split_seed : int
        Seed of the split. The split is a deterministic function of the image identifiers
        (paths) and this seed, so ``inference.py`` can recover it without extra files.
    dependence_bins : int
        Number of bins per axis of the contingency table used to measure pairwise dependence
        between p-values (v1: ``--chi2_bins``).
    cramers_v_threshold : float
        Two statistics are treated as independent when the Cramer's V of their p-values is
        below this threshold (v1: ``--cremer_v_threshold``).
    cramers_v_bias_correction : bool
        Use the bias-corrected Cramer's V (Bergsma, 2013). Under independence the
        uncorrected V is about ``sqrt((bins - 1) / n)`` (0.083 with 15 bins and 2,000 images),
        so on a small selection set it exceeds the threshold for every pair; the corrected V
        stays near 0. v1 used the uncorrected statistic.
    calibration_check : str
        ``"level"`` (default): keep a candidate group only if the rejection rate of its
        aggregate score at ``alpha`` on the selection images is not significantly above
        ``alpha`` (one-sided exact binomial test at ``check_significance``). This targets the
        dependence error at the level actually used. ``"ks"`` is the v1 check (a KS test on
        1,000 subsampled scores whose p-value must lie in ``0.5 +/- ks_pvalue_abs_threshold``);
        ``"none"`` skips the check.
    check_significance : float
        Significance level of the binomial test in the level check.
    ks_pvalue_abs_threshold, ks_subsample :
        Parameters of the v1 KS check.
    preferred_statistics : tuple of str
        Statistics to favour when several groups pass the checks (substring match, as in v1).
    v1_selection : bool
        Reproduce the v1 group search exactly: uncorrected Cramer's V on the full table with
        failed tests counted as *independent*, statistics without an independent partner
        excluded, and ties broken by the order of ``networkx.find_cliques``. Set by
        :meth:`legacy`.

    Certificates
    ------------
    delta : float
        The reference-set certificate holds with probability at least ``1 - delta`` over the
        reference images.
    seed : int
        Seed for randomized tie-breaking and for the v1 KS subsampling.
    """

    # decision
    alpha: float = 0.05
    aggregation: str = "minp"
    stouffer_clip: Union[str, float] = "auto"
    tail: str = "two-sided"
    decision: str = "le"

    # empirical p-values
    ecdf: str = "exact"
    cdf_bins: int = 500
    ties: str = "randomize"
    pvalue: str = "ecdf"

    # selection of the statistics
    selection: str = "split"
    selection_fraction: float = 0.3
    split_seed: int = 0
    dependence_bins: int = 15
    cramers_v_threshold: float = 0.07
    cramers_v_bias_correction: bool = True
    calibration_check: str = "level"
    check_significance: float = 0.05
    ks_pvalue_abs_threshold: float = 0.45
    ks_subsample: int = 1000
    preferred_statistics: Tuple[str, ...] = ()
    v1_selection: bool = False

    # certificates and randomness
    delta: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        # Normalize list-like inputs so that the dataclass stays hashable.
        object.__setattr__(self, "preferred_statistics", tuple(self.preferred_statistics or ()))
        self.validate()

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        """Raise ``ValueError`` if any field is out of range."""

        def choice(name: str, value: Any, options: Tuple[str, ...]) -> None:
            if value not in options:
                raise ValueError(f"{name} must be one of {options}, got {value!r}")

        choice("aggregation", self.aggregation, AGGREGATIONS)
        choice("ecdf", self.ecdf, ECDF_KINDS)
        choice("ties", self.ties, TIE_POLICIES)
        choice("pvalue", self.pvalue, PVALUE_KINDS)
        choice("tail", self.tail, TAILS)
        choice("selection", self.selection, SELECTION_MODES)
        choice("calibration_check", self.calibration_check, CALIBRATION_CHECKS)
        choice("decision", self.decision, DECISION_RULES)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha}")
        if not 0.0 < self.delta < 1.0:
            raise ValueError(f"delta must lie in (0, 1), got {self.delta}")
        if not 0.0 < self.selection_fraction < 1.0:
            raise ValueError(f"selection_fraction must lie in (0, 1), got {self.selection_fraction}")
        if not 0.0 < self.check_significance < 1.0:
            raise ValueError(f"check_significance must lie in (0, 1), got {self.check_significance}")
        if self.stouffer_clip != "auto":
            c = float(self.stouffer_clip)
            if not 0.0 < c < 0.5:
                raise ValueError(f"stouffer_clip must be 'auto' or lie in (0, 1/2), got {self.stouffer_clip}")
        if self.dependence_bins < 2:
            raise ValueError("dependence_bins must be at least 2")
        if self.cdf_bins < 2:
            raise ValueError("cdf_bins must be at least 2")
        if self.ecdf == "binned" and (self.ties != "plugin" or self.pvalue != "ecdf"):
            raise ValueError("ecdf='binned' reproduces v1 and requires ties='plugin' and pvalue='ecdf'")

    # ------------------------------------------------------------------ helpers
    @property
    def base_aggregation(self) -> str:
        """The aggregation family (``minp``, ``bonferroni`` or ``stouffer``)."""
        name = self.aggregation.replace("v1-", "").replace("manual-", "")
        return name

    def resolve_stouffer_clip(self, n_calibration: int) -> float:
        """Clipping level ``c`` of Stouffer's rule for a reference set of ``n_calibration`` images."""
        if self.stouffer_clip == "auto":
            return 0.5 / max(int(n_calibration), 1)
        return float(self.stouffer_clip)

    def replace(self, **changes: Any) -> "RealStatsConfig":
        """Return a copy with some fields changed (the config itself is immutable)."""
        return replace(self, **changes)

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-serializable dictionary of all fields."""
        d = asdict(self)
        d["preferred_statistics"] = list(self.preferred_statistics)
        return d

    @classmethod
    def legacy(cls, ensemble_test: str = "minp", **overrides: Any) -> "RealStatsConfig":
        """Configuration that reproduces the original (v1, AISTATS 2026) release.

        Parameters
        ----------
        ensemble_test : {"minp", "stouffer", "manual-stouffer"}
            The v1 ``--ensemble_test`` value.
        **overrides
            Any other field, e.g. ``alpha``, ``cdf_bins``, ``dependence_bins``,
            ``cramers_v_threshold``, ``ks_pvalue_abs_threshold``, ``preferred_statistics``.
        """
        v1_names = {"minp": "v1-minp", "stouffer": "v1-stouffer", "manual-stouffer": "v1-manual-stouffer"}
        if ensemble_test not in v1_names:
            raise ValueError(f"unknown v1 ensemble test {ensemble_test!r}")
        params: Dict[str, Any] = dict(
            aggregation=v1_names[ensemble_test],
            stouffer_clip=FLOAT32_EPS,
            decision="lt",
            ecdf="binned",
            ties="plugin",
            pvalue="ecdf",
            selection="reuse",
            cramers_v_bias_correction=False,
            calibration_check="ks",
            v1_selection=True,
        )
        params.update(overrides)
        return cls(**params)
