"""Command-line options of the RealStats statistical layer, shared by pipeline.py and inference.py.

All v1 flags keep their names and meaning. The flags added here default to ``None``, meaning
"use the v2 default" (see ``realstats/config.py``); ``--legacy`` switches every default to the
v1 behaviour so that published numbers can be reproduced, and explicit flags still override.
"""
import argparse

from realstats import RealStatsConfig

ENSEMBLE_TESTS = ["minp", "bonferroni", "stouffer", "manual-stouffer"]
_AGGREGATION_OF = {"minp": "minp", "bonferroni": "bonferroni", "stouffer": "stouffer", "manual-stouffer": "stouffer"}


def _clip(value):
    if value is None or value == "auto":
        return value
    try:
        return float(value)
    except ValueError as exc:  # pragma: no cover - argparse reports it
        raise argparse.ArgumentTypeError("--stouffer_clip must be 'auto' or a number in (0, 1/2)") from exc


def add_realstats_arguments(parser: argparse.ArgumentParser, inference_only: bool = False) -> None:
    """Add the v2 statistical options to ``parser`` (in their own help section)."""
    g = parser.add_argument_group(
        "statistical layer (v2)",
        "How p-values are computed, statistics selected and results certified. Defaults follow the finite-sample analysis; "
        "--legacy reproduces v1 exactly.",
    )
    g.add_argument("--legacy", action="store_true",
                   help="Reproduce the v1 (AISTATS 2026) statistical layer and noise seeding exactly.")
    g.add_argument("--ecdf", choices=["exact", "binned"], default=None,
                   help="Exact empirical CDF (default) or the v1 histogram CDF with --cdf_bins bins.")
    g.add_argument("--ties", choices=["randomize", "conservative", "plugin"], default=None,
                   help="Treatment of test values tied with reference values (default: randomize).")
    g.add_argument("--pvalue_kind", choices=["ecdf", "conformal"], default=None,
                   help="Plug-in ECDF p-values (default, as analysed) or rank-based conformal p-values.")
    g.add_argument("--selection", choices=["split", "reuse", "none"], default=None,
                   help="split (default): select on part of the reference images and compute ECDFs on the rest; "
                        "reuse (v1): select and calibrate on the same images; none: use all statistics.")
    g.add_argument("--selection_fraction", type=float, default=None,
                   help="Fraction of reference images used for selection with --selection split (default 0.3).")
    g.add_argument("--split_seed", type=int, default=None,
                   help="Seed of the reference split; the split is a hash of the image paths and this seed (default 0).")
    g.add_argument("--calibration_check", choices=["level", "ks", "none"], default=None,
                   help="level (default): binomial test of the rejection rate at the threshold on the selection images; "
                        "ks: the v1 KS window check.")
    g.add_argument("--check_significance", type=float, default=None,
                   help="Significance of the level check (default 0.05).")
    g.add_argument("--no_v_bias_correction", action="store_true",
                   help="Use the uncorrected Cramer's V (v1) instead of the bias-corrected one.")
    g.add_argument("--stouffer_clip", type=_clip, default=None,
                   help="Clipping level c of Stouffer inputs: 'auto' (default, 1/(2n)) or a number in (0, 1/2).")
    g.add_argument("--delta", type=float, default=None,
                   help="The certificate holds with probability at least 1 - delta over the reference images (default 0.05).")
    g.add_argument("--decision", choices=["le", "lt"], default=None,
                   help="Reject when score <= threshold (default, as analysed) or score < threshold (v1).")
    g.add_argument("--noise_seeding", choices=["per_batch", "legacy"], default=None,
                   help="per_batch (default): fresh, reproducible noise per batch for randomized statistics, cached in "
                        "separate directories; legacy: v1 seeding, reuses v1 caches.")
    g.add_argument("--report_path", type=str, default=None,
                   help="Where to write the JSON report (default: <output_dir>/realstats_report.json).")
    if inference_only:
        g.add_argument("--num_candidates", type=int, default=None,
                       help="Number of candidate statistics the keys were selected from, if they were selected on these "
                            "same reference images (only with --selection reuse); used by the certificate.")


def config_from_args(args: argparse.Namespace):
    """Return ``(RealStatsConfig, noise_seeding)`` from parsed arguments of pipeline.py or inference.py."""
    common = dict(alpha=args.threshold, seed=args.seed)
    for attr, field in (("cdf_bins", "cdf_bins"), ("chi2_bins", "dependence_bins"),
                        ("cremer_v_threshold", "cramers_v_threshold"), ("ks_pvalue_abs_threshold", "ks_pvalue_abs_threshold")):
        if getattr(args, attr, None) is not None:
            common[field] = getattr(args, attr)
    if getattr(args, "preferred_statistics", None):
        common["preferred_statistics"] = tuple(args.preferred_statistics)

    if args.legacy:
        if args.ensemble_test == "bonferroni":
            raise SystemExit("--legacy supports the v1 ensemble tests only (minp, stouffer, manual-stouffer)")
        config = RealStatsConfig.legacy(ensemble_test=args.ensemble_test, **common)
        noise_seeding = "legacy"
    else:
        config = RealStatsConfig(aggregation=_AGGREGATION_OF[args.ensemble_test], **common)
        noise_seeding = "per_batch"

    overrides = {
        "ecdf": args.ecdf,
        "ties": args.ties,
        "pvalue": args.pvalue_kind,
        "selection": args.selection,
        "selection_fraction": args.selection_fraction,
        "split_seed": args.split_seed,
        "calibration_check": args.calibration_check,
        "check_significance": args.check_significance,
        "stouffer_clip": args.stouffer_clip,
        "delta": args.delta,
        "decision": args.decision,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if args.no_v_bias_correction:
        overrides["cramers_v_bias_correction"] = False
    if overrides.get("ecdf") == "binned" and not args.legacy:
        overrides.setdefault("ties", "plugin")
    if overrides:
        config = config.replace(**overrides)
    if args.noise_seeding is not None:
        noise_seeding = args.noise_seeding
    return config, noise_seeding
