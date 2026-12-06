"""RealStatsDetector: the complete statistical layer of RealStats.

The detector works on statistic *values*; computing them (RIGID, manifold bias, ...) is the
job of ``stat_test.py`` and ``processing/``. A typical use::

    from realstats import RealStatsConfig, RealStatsDetector

    det = RealStatsDetector(RealStatsConfig(alpha=0.05))
    det.fit(reference_stats, image_ids=reference_paths)   # dict: name -> values on real images
    scores = det.score(test_stats)                          # aggregated p-values
    is_fake = det.predict(test_stats)                       # score <= alpha
    print(det.format_report())                              # what was selected, and what is certified

``fit`` performs, in order:

1. **Split** the real reference images into a *selection* part and a *calibration* part
   (``selection="split"``, default), so that the ECDFs are computed on images that played no
   role in choosing the statistics.
2. **Select** a group of approximately independent statistics whose aggregate passes the
   calibration check, using p-values computed within the selection part.
3. **Calibrate**: build the exact ECDF of every selected statistic on the calibration part.
4. **Certify**: compute the finite-sample type-I bound of the resulting detector, the
   reference-set sizes that the theory requires, and warnings (ties, small reference set,
   Stouffer under dependence, ...).

Scores of new images are aggregated two-sided p-values; an image is declared fake when its
score is at most ``alpha``. ``evaluate_real`` checks the false positive rate on real images
from a deployment domain, the one error term that the reference images cannot reveal.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import guarantees as G
from .aggregation import aggregate, minp_threshold, reject
from .config import RealStatsConfig
from .diagnostics import fpr_summary, images_to_certify
from .ecdf import BinnedCDF, EmpiricalCDF
from .selection import Split, SelectionResult, select_statistics, split_reference

__all__ = ["RealStatsDetector"]


def _stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _to_matrix(stats: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    missing = [k for k in keys if k not in stats]
    if missing:
        raise KeyError(f"missing statistics: {missing}")
    cols = [np.asarray(stats[k], dtype=np.float64).ravel() for k in keys]
    lengths = {c.size for c in cols}
    if len(lengths) != 1:
        raise ValueError(f"statistics have different numbers of images: {sorted(lengths)}")
    return np.column_stack(cols)


class RealStatsDetector:
    """Select, calibrate, aggregate and certify RealStats statistics.

    Parameters
    ----------
    config : RealStatsConfig, optional
        All statistical choices; the defaults follow the finite-sample analysis. Use ``RealStatsConfig.legacy()`` to reproduce v1.

    Attributes (after ``fit``)
    --------------------------
    selected_ : list of str
        Names of the selected statistics, in the order of the p-value columns.
    cdfs_ : dict
        ECDF of each selected statistic on the calibration images.
    split_ : Split or None
        Indices of the selection and calibration images (``selection="split"``).
    selection_ : SelectionResult or None
        Details of the selection stage.
    report_ : dict
        JSON-serializable report (see :meth:`format_report`).
    """

    def __init__(self, config: Optional[RealStatsConfig] = None):
        self.config = config or RealStatsConfig()
        self.selected_: List[str] = []
        self.cdfs_: Dict[str, object] = {}
        self.split_: Optional[Split] = None
        self.selection_: Optional[SelectionResult] = None
        self.report_: Dict = {}
        self.stouffer_clip_: Optional[float] = None
        self.n_candidates_: int = 0
        self.selected_on_reference_: bool = False

    # ------------------------------------------------------------------ fitting
    def fit(
        self,
        reference_stats: Mapping[str, np.ndarray],
        *,
        image_ids: Optional[Sequence[str]] = None,
        selected: Optional[Sequence[str]] = None,
        n_candidates: Optional[int] = None,
    ) -> "RealStatsDetector":
        """Select and calibrate the statistics on real reference images.

        Parameters
        ----------
        reference_stats : mapping from statistic name to array of shape (n,)
            Values of every candidate statistic on the same ``n`` real reference images.
            Values must be finite (drop images or statistics with NaN first).
        image_ids : sequence of str, optional
            Identifiers (paths) of the reference images. With ``selection="split"`` the split is
            a deterministic function of these identifiers and ``config.split_seed``; without
            them it depends on the image order.
        selected : sequence of str, optional
            Skip selection and use these statistics (inference-only mode). With
            ``selection="split"`` the ECDFs are still computed on the calibration part only, so
            a detector re-created at inference time matches the one fitted by the pipeline.
        n_candidates : int, optional
            Number of candidate statistics among which ``selected`` was chosen. Needed for the
            certificate when the selection reused the reference images (``selection="reuse"``).

        Returns
        -------
        self
        """
        cfg = self.config
        keys = list(reference_stats.keys())
        if not keys:
            raise ValueError("no statistics given")
        X = _to_matrix(reference_stats, keys)
        if not np.all(np.isfinite(X)):
            bad = [k for j, k in enumerate(keys) if not np.all(np.isfinite(X[:, j]))]
            raise ValueError(f"reference values of {bad} contain NaN or inf; remove them first")
        n, M = X.shape
        if image_ids is not None and len(image_ids) != n:
            raise ValueError("image_ids must have one entry per reference image")

        # 1. split -----------------------------------------------------------------
        if cfg.selection == "split":
            self.split_ = split_reference(n=n, image_ids=image_ids, fraction=cfg.selection_fraction, seed=cfg.split_seed)
            sel_idx, cal_idx = self.split_.selection, self.split_.calibration
        else:
            self.split_ = None
            sel_idx = cal_idx = np.arange(n)

        # 2. select ----------------------------------------------------------------
        if selected is not None:
            selected = list(selected)
            unknown = [k for k in selected if k not in keys]
            if unknown:
                raise KeyError(f"selected statistics not found among the reference statistics: {unknown}")
            self.selection_ = None
            self.n_candidates_ = int(n_candidates or len(selected))
        elif cfg.selection == "none":
            selected = keys
            self.selection_ = None
            self.n_candidates_ = M
        else:
            P_sel = self._in_sample_pvalues(reference_stats, keys, sel_idx)
            clip = cfg.resolve_stouffer_clip(len(sel_idx))
            self.selection_ = select_statistics(
                P_sel,
                keys,
                alpha=cfg.alpha,
                aggregation=cfg.aggregation,
                stouffer_clip=clip,
                dependence_bins=cfg.dependence_bins,
                cramers_v_threshold=cfg.cramers_v_threshold,
                bias_correction=cfg.cramers_v_bias_correction,
                calibration_check=cfg.calibration_check,
                check_significance=cfg.check_significance,
                ks_pvalue_abs_threshold=cfg.ks_pvalue_abs_threshold,
                ks_subsample=cfg.ks_subsample,
                preferred_statistics=cfg.preferred_statistics,
                rule=cfg.decision,
                v1_dependence=cfg.v1_selection,
            )
            selected = self.selection_.selected
            self.n_candidates_ = M
        self.selected_ = list(selected)
        # Did the choice of statistics depend on the calibration (ECDF) images?
        self.selected_on_reference_ = cfg.selection == "reuse" and (self.selection_ is not None or self.n_candidates_ > len(self.selected_))

        # 3. calibrate ---------------------------------------------------------------
        self.cdfs_ = {}
        for key in self.selected_:
            if cfg.ecdf == "binned":
                # v1 built its histograms in the statistics' own dtype (float32 from the cache).
                raw = np.asarray(reference_stats[key]).ravel()[cal_idx]
                self.cdfs_[key] = BinnedCDF(raw, bins=cfg.cdf_bins, name=key)
            else:
                self.cdfs_[key] = EmpiricalCDF(X[cal_idx, keys.index(key)], name=key)
        self.stouffer_clip_ = cfg.resolve_stouffer_clip(len(cal_idx))

        # 4. certify -----------------------------------------------------------------
        self.report_ = self._build_report(n_reference=n, n_selection=len(sel_idx), n_calibration=len(cal_idx))
        for w in self.report_["warnings"]:
            warnings.warn(w, stacklevel=2)
        return self

    def _in_sample_pvalues(self, stats: Mapping[str, np.ndarray], keys: Sequence[str], idx: np.ndarray) -> np.ndarray:
        """p-values of the selection images against ECDFs of the selection images themselves."""
        cfg = self.config
        P = np.empty((len(idx), len(keys)))
        for j, key in enumerate(keys):
            values = np.asarray(stats[key]).ravel()[idx]
            if cfg.ecdf == "binned":
                P[:, j] = BinnedCDF(values, bins=cfg.cdf_bins, name=key).pvalues(values, tail=cfg.tail)
            else:
                values = values.astype(np.float64)
                cdf = EmpiricalCDF(values, name=key)
                P[:, j] = cdf.pvalues(values, tail=cfg.tail, ties=cfg.ties, kind=cfg.pvalue, rng=self._rng("selection", key))
        return P

    def _rng(self, stage: str, key: str) -> np.random.Generator:
        return np.random.default_rng([self.config.seed, _stable_int(f"{stage}:{key}")])

    # ------------------------------------------------------------------ scoring
    def _check_fitted(self) -> None:
        if not self.cdfs_:
            raise RuntimeError("call fit() first")

    def pvalues(self, stats: Mapping[str, np.ndarray]) -> np.ndarray:
        """Per-statistic p-values, shape ``(N, K)``, columns in the order of ``selected_``.

        Randomized tie-breaking is reproducible: it depends only on ``config.seed``, the
        statistic, and the order of the images.
        """
        self._check_fitted()
        cfg = self.config
        X = _to_matrix(stats, self.selected_)
        P = np.empty_like(X)
        for j, key in enumerate(self.selected_):
            cdf = self.cdfs_[key]
            if isinstance(cdf, BinnedCDF):
                P[:, j] = cdf.pvalues(np.asarray(stats[key]).ravel(), tail=cfg.tail)  # v1: native dtype
            else:
                P[:, j] = cdf.pvalues(X[:, j], tail=cfg.tail, ties=cfg.ties, kind=cfg.pvalue, rng=self._rng("score", key))
        n_nan = int(np.isnan(P).any(axis=1).sum())
        if n_nan:
            warnings.warn(f"{n_nan} image(s) have NaN statistics; their score is NaN and they are not flagged", stacklevel=2)
        return P

    def aggregate(self, pvalues) -> np.ndarray:
        """Aggregate a ``(N, K)`` matrix of p-values (columns in the order of ``selected_``)."""
        self._check_fitted()
        return aggregate(pvalues, self.config.aggregation, stouffer_clip=self.stouffer_clip_)

    def decide(self, scores) -> np.ndarray:
        """``True`` where ``scores`` lead to rejection at level ``config.alpha`` (NaN: never)."""
        return reject(scores, self.config.alpha, self.config.decision)

    def score(self, stats: Mapping[str, np.ndarray]) -> np.ndarray:
        """Aggregated p-values (small = evidence that the image is fake)."""
        return self.aggregate(self.pvalues(stats))

    def predict(self, stats: Mapping[str, np.ndarray]) -> np.ndarray:
        """``True`` for images declared fake at level ``config.alpha``."""
        return self.decide(self.score(stats))

    # ------------------------------------------------------------------ checks
    def evaluate_real(self, stats: Mapping[str, np.ndarray], confidence: float = 0.95, name: str = "real images") -> Dict:
        """False positive rate on *real* images, with exact confidence bounds.

        Use real images from the deployment domain: the type-I error of RealStats is relative
        to its reference images, and shift between them and deployment images is not visible
        on the reference set (on the data released with RealStats, it moves the false positive
        rate at alpha = 0.05 between 0.016 and 0.27 across sources). The result is also stored
        in ``report_["real_image_checks"]``.
        """
        rejected = self.predict(stats)
        summary = fpr_summary(rejected, confidence=confidence, alpha=self.config.alpha)
        summary["name"] = name
        summary["images_needed_for_1.5alpha_certificate"] = images_to_certify(self.config.alpha, 0.5, confidence)
        self.report_.setdefault("real_image_checks", []).append(summary)
        return summary

    # ------------------------------------------------------------------ reporting
    def _build_report(self, n_reference: int, n_selection: int, n_calibration: int) -> Dict:
        cfg = self.config
        K = len(self.selected_)
        alpha, delta = cfg.alpha, cfg.delta
        agg = cfg.base_aggregation
        warns: List[str] = []
        M_union = self.n_candidates_ if self.selected_on_reference_ else None

        report: Dict = {
            "config": cfg.to_dict(),
            "n_reference_images": n_reference,
            "n_selection_images": n_selection if cfg.selection == "split" else (n_reference if self.selection_ else 0),
            "n_calibration_images": n_calibration,
            "n_candidate_statistics": self.n_candidates_,
            "selected": list(self.selected_),
            "K": K,
            "stouffer_clip": self.stouffer_clip_ if agg == "stouffer" else None,
            "ties_in_reference": {k: int(c.n_tied) for k, c in self.cdfs_.items() if c.n_tied},
        }
        if self.selection_ is not None:
            report["selection"] = self.selection_.summary()

        guar: Dict = {"delta": delta}
        if agg in ("minp", "bonferroni"):
            correction = "sidak" if agg == "minp" else "bonferroni"
            bound = G.theorem2_fpr_bound(n_calibration, K, alpha, delta, M=M_union, correction=correction)
            guar.update(
                {
                    "type_I_bound_without_shift": bound,
                    "statement": (
                        f"With probability >= {1 - delta:.2f} over the calibration images, the false positive rate "
                        f"on real images distributed like the reference images is at most {bound:.4f}, "
                        "under any dependence among the selected statistics (Theorem 2). Add the shift term for "
                        "other real images; check it with evaluate_real()."
                    ),
                    "per_statistic_threshold": minp_threshold(alpha, K) if agg == "minp" else alpha / K,
                    "power_threshold_tau": G.theorem2_power_threshold(n_calibration, K, alpha, delta, M=M_union),
                    "selection_reused_calibration_images": bool(self.selected_on_reference_),
                    "union_bound_over_candidates": M_union,
                    "uniform_analysis_bound_theorem1": G.theorem1_fpr_bound(n_calibration, K, alpha, delta, union_size=M_union or K),
                }
            )
            eta = alpha / 2
            base = G.alpha_bar(alpha) if correction == "sidak" else alpha
            needed = G.theorem2_required_n(K, alpha, delta, eta, M=M_union, correction=correction)
            necessary = G.theorem3_necessary_n(K, base + eta, min(delta, 0.5))
            guar["required_n_for_excess_alpha_over_2"] = needed
            guar["necessary_n_for_excess_alpha_over_2"] = necessary
            if n_calibration < necessary:
                warns.append(
                    f"The calibration set ({n_calibration} images) is smaller than the {necessary} images that ANY "
                    f"guarantee of type-I error <= {base + eta:.4f} requires for K={K} at alpha={alpha} "
                    "(Theorem 3). Use more reference images, fewer statistics, or a larger alpha."
                )
            elif bound > 2 * alpha:
                warns.append(
                    f"The certified type-I bound {bound:.4f} exceeds twice alpha={alpha}. About {needed} calibration "
                    f"images would bring the ECDF-induced excess below alpha/2 (Theorem 2)."
                )
        else:  # Stouffer
            guar["type_I_bound_without_shift"] = None
            guar["statement"] = (
                "No useful finite-sample bound is available for Stouffer aggregation: its Lipschitz constant after "
                "clipping is too large for Theorem 1, and its type-I error depends on the dependence among the "
                "statistics (Proposition 2). Check calibration on held-out real images with evaluate_real()."
            )
            rho = self.selection_.rho_bar if self.selection_ is not None else float("nan")
            if K >= 2 and np.isfinite(rho):
                predicted = G.stouffer_fpr_under_correlation(alpha, K, rho)
                guar["rho_bar_probit_selection_images"] = rho
                guar["predicted_type_I_error_from_rho_bar"] = predicted
                if predicted > 1.2 * alpha:
                    warns.append(
                        f"Stouffer: the average correlation of the probit-transformed p-values on the selection images is "
                        f"{rho:.3f}, which predicts a type-I error of {predicted:.3f} at alpha={alpha} (Proposition 2). "
                        "Consider minimum-p aggregation or a stricter independence threshold."
                    )
            if cfg.selection == "reuse":
                warns.append(
                    "Stouffer with selection='reuse': the uniformity check ran on the calibration images themselves and "
                    "is optimistically biased; prefer selection='split'."
                )
        report["guarantees"] = guar

        if report["ties_in_reference"] and cfg.ties == "plugin":
            warns.append(
                "Tied reference values found with ties='plugin'; the right tail is then slightly anti-conservative. "
                "Use ties='randomize' (default) or 'conservative'."
            )
        if cfg.ecdf == "binned":
            warns.append("ecdf='binned' (v1) is not covered by the guarantees; use ecdf='exact'.")
        report["warnings"] = warns
        return report

    def format_report(self) -> str:
        """Human-readable summary of the fitted detector."""
        r = self.report_
        if not r:
            return "RealStatsDetector (not fitted)"
        cfg = r["config"]
        lines = [
            "RealStats detector",
            f"  aggregation        {cfg['aggregation']}   alpha = {cfg['alpha']}",
            f"  reference images   {r['n_reference_images']} "
            f"(selection {r['n_selection_images']}, calibration {r['n_calibration_images']}, mode '{cfg['selection']}')",
            f"  statistics         {r['K']} selected of {r['n_candidate_statistics']}",
        ]
        for key in r["selected"]:
            lines.append(f"                     - {key}")
        g = r["guarantees"]
        if g.get("type_I_bound_without_shift") is not None:
            lines.append(
                f"  certified FPR      <= {g['type_I_bound_without_shift']:.4f} without shift "
                f"(probability >= {1 - g['delta']:.2f} over the calibration images; any dependence)"
            )
            lines.append(
                f"  reference size     needed {g['required_n_for_excess_alpha_over_2']} for excess alpha/2; "
                f"necessary {g['necessary_n_for_excess_alpha_over_2']}"
            )
        else:
            lines.append("  certified FPR      not available for Stouffer; check on held-out real images")
            if "predicted_type_I_error_from_rho_bar" in g:
                lines.append(
                    f"  dependence         rho_bar = {g['rho_bar_probit_selection_images']:.3f} -> predicted FPR "
                    f"{g['predicted_type_I_error_from_rho_bar']:.3f}"
                )
        for chk in r.get("real_image_checks", []):
            lines.append(
                f"  {chk['name']:<18} FPR {chk['fpr']:.4f} [{chk['ci_low']:.4f}, {chk['ci_high']:.4f}] "
                f"on {chk['n_images']} images; <= {chk['upper_bound_one_sided']:.4f} with {chk['confidence']:.0%} confidence"
            )
        for w in r["warnings"]:
            lines.append(f"  warning: {w}")
        return "\n".join(lines)

    def to_json(self, path: Optional[str] = None) -> str:
        """Serialize the report to JSON (and write it to ``path`` if given)."""
        text = json.dumps(self.report_, indent=2, default=_json_default)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON serializable: {type(obj)}")
