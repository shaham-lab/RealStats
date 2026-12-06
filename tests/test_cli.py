"""Tests of cli_options: mapping of command-line flags to RealStatsConfig."""
import argparse

import pytest

from cli_options import add_realstats_arguments, config_from_args
from realstats import FLOAT32_EPS


def parse(argv, inference_only=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ensemble_test", default="minp")
    parser.add_argument("--cdf_bins", type=int, default=500)
    parser.add_argument("--chi2_bins", type=int, default=10)
    parser.add_argument("--cremer_v_threshold", type=float, default=0.05)
    parser.add_argument("--ks_pvalue_abs_threshold", type=float, default=0.4)
    parser.add_argument("--preferred_statistics", nargs="*", default=["RIGID.DINO.05"])
    add_realstats_arguments(parser, inference_only=inference_only)
    return parser.parse_args(argv)


def test_defaults_are_v2():
    cfg, noise = config_from_args(parse([]))
    assert noise == "per_batch"
    assert (cfg.aggregation, cfg.ecdf, cfg.ties, cfg.selection, cfg.calibration_check, cfg.decision) == (
        "minp", "exact", "randomize", "split", "level", "le")
    assert cfg.dependence_bins == 10 and cfg.cramers_v_threshold == 0.05 and cfg.preferred_statistics == ("RIGID.DINO.05",)


def test_legacy_flag_reproduces_v1():
    cfg, noise = config_from_args(parse(["--legacy", "--ensemble_test", "manual-stouffer", "--cdf_bins", "400"]))
    assert noise == "legacy"
    assert cfg.aggregation == "v1-manual-stouffer" and cfg.ecdf == "binned" and cfg.cdf_bins == 400
    assert cfg.selection == "reuse" and cfg.calibration_check == "ks" and cfg.decision == "lt"
    assert cfg.stouffer_clip == FLOAT32_EPS and cfg.v1_selection


def test_explicit_flags_override():
    cfg, noise = config_from_args(parse([
        "--ensemble_test", "stouffer", "--selection", "reuse", "--ties", "conservative", "--stouffer_clip", "1e-4",
        "--delta", "0.1", "--noise_seeding", "legacy", "--selection_fraction", "0.5", "--no_v_bias_correction",
    ]))
    assert cfg.aggregation == "stouffer" and cfg.selection == "reuse" and cfg.ties == "conservative"
    assert cfg.stouffer_clip == 1e-4 and cfg.delta == 0.1 and cfg.selection_fraction == 0.5
    assert not cfg.cramers_v_bias_correction and noise == "legacy"


def test_binned_without_legacy_switches_to_plugin_ties():
    cfg, _ = config_from_args(parse(["--ecdf", "binned"]))
    assert cfg.ecdf == "binned" and cfg.ties == "plugin"


def test_inference_only_flag_and_errors():
    args = parse(["--num_candidates", "12"], inference_only=True)
    assert args.num_candidates == 12
    with pytest.raises(SystemExit):
        config_from_args(parse(["--legacy", "--ensemble_test", "bonferroni"]))
