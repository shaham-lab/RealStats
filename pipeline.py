"""RealStats end-to-end run: compute statistics, select and calibrate them, evaluate.

    python pipeline.py --statistics RIGID.DINO.05 RIGID.CLIPOPENAI.05 ... --ensemble_test minp

The statistical layer is configured by the flags in ``cli_options.py`` (``--selection``,
``--ecdf``, ``--ties``, ``--calibration_check``, ...); ``--legacy`` reproduces v1 exactly.
Besides AUC and AP, the run reports the false positive rate on the held-out real images with
an exact confidence interval, and writes a JSON report with the selected statistics and the
finite-sample certificate (``<output_dir>/realstats_report.json`` by default).
"""
import os
import signal
import sys
import argparse
from urllib.parse import urlparse

import torch.multiprocessing as mp

from statistics_factory import STATISTIC_HISTOGRAMS

mp.set_start_method("spawn", force=True)
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_curve, auc  # noqa: E402
from torchvision import transforms  # noqa: E402
from torch.utils.data import ConcatDataset  # noqa: E402

from cli_options import ENSEMBLE_TESTS, add_realstats_arguments, config_from_args  # noqa: E402
from datasets_factory import DatasetFactory, DatasetType  # noqa: E402
from realstats.diagnostics import fpr_summary  # noqa: E402
from stat_test import TestType, main_multiple_patch_test  # noqa: E402
from utils import set_seed, balanced_testset  # noqa: E402


def shutdown(signum, frame):
    print("Ctrl+C received, terminating workers...")
    for p in mp.active_children():
        p.terminate()
    sys.exit(0)


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

parser = argparse.ArgumentParser(description='Statistic and Patch Testing Pipeline')
parser.add_argument('--batch_size', type=int, default=128, help='Batch size for data loading.')
parser.add_argument('--sample_size', type=int, default=512, help='Sample input size after downscale.')
parser.add_argument('--patch_divisors', type=int, nargs='+', default=[0], help='Divisors to calculate patch sizes as sample_size // 2^i.')
parser.add_argument('--threshold', type=float, default=0.05, help='Significance level alpha: an image is flagged as fake when its score is at most alpha.')
parser.add_argument('--ensemble_test', choices=ENSEMBLE_TESTS, default='minp',
                    help='Aggregation rule. minp (default) is valid under any dependence among the statistics; '
                         'bonferroni removes its O(alpha^2) term; stouffer and manual-stouffer (both clipped in v2) '
                         'need nearly independent statistics.')
parser.add_argument('--dataset_type', type=str, default='ALL', choices=[e.name for e in DatasetType], help='Type of dataset configuration to use.')
parser.add_argument('--output_dir', type=str, default='outputs', help='Directory to save logs and artifacts.')
parser.add_argument('--pkls_dir', type=str, default='pkls/AIStats/new_stats', help='Path where to save pkls.')
parser.add_argument('--num_samples_per_class', type=int, default=-1, help='Number of samples per class for inference dataset.')
parser.add_argument('--num_data_workers', type=int, default=2, help='Number of workers for data loading.')
parser.add_argument('--max_workers', type=int, default=3, help='Maximum number of threads for parallel processing.')
parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility.')
parser.add_argument('--statistics', type=str, nargs='+', default=[k for k in STATISTIC_HISTOGRAMS if k.startswith("RIGID.") and any(k.endswith(suffix) for suffix in [".05", ".10"])])
parser.add_argument('--chi2_bins', type=int, default=10, help='Bins per axis of the contingency table used for pairwise dependence of p-values.')
parser.add_argument('--cdf_bins', type=int, default=500, help='Number of bins of the histogram CDF (only with --ecdf binned or --legacy).')
parser.add_argument('--uniform_p_threshold', type=float, default=0.05, help='Unused; kept for compatibility.')
parser.add_argument('--ks_pvalue_abs_threshold', type=float, default=0.4, help='Window of the v1 KS check (only with --calibration_check ks or --legacy).')
parser.add_argument('--cremer_v_threshold', type=float, default=0.05, help="Pairs with Cramer's V below this threshold count as independent.")
parser.add_argument('--preferred_statistics', type=str, nargs='*', default=["RIGID.DINO.05", "RIGID.CLIPOPENAI.05", "RIGID.DINO.10", "RIGID.CLIPOPENAI.10"], help='Statistics to prioritize when selecting the independent clique.')
parser.add_argument('--latent_noise_csv', type=str, default=None, help='CSV with precomputed LatentNoiseCriterion_original (manifold bias) scores.')
parser.add_argument('--gpu', type=str, default='1', help='GPU device(s) to use, e.g., "0", "1", or "0,1".')
parser.add_argument('--run_id', type=str, default='none', help='Unique identifier for this MLflow run.')
parser.add_argument('--experiment_id', type=str, default='default', help='Name or ID of the MLflow experiment.')
parser.add_argument('--use_mlflow', type=int, default=0, help='Enable or disable MLflow logging.')
add_realstats_arguments(parser)

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
if args.latent_noise_csv:
    os.environ["LATENT_NOISE_CRITERION_ORIGINAL_CSV"] = os.path.abspath(args.latent_noise_csv)


def run_pipeline(logger=None):
    set_seed(args.seed)
    realstats_config, noise_seeding = config_from_args(args)

    dataset_pkls_dir = args.pkls_dir
    os.makedirs(dataset_pkls_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((args.sample_size, args.sample_size)),
        transforms.ToTensor()
    ])

    datasets = DatasetFactory.create_dataset(dataset_type=args.dataset_type, transform=transform)
    reference_dataset = datasets['reference_real']
    test_real_dataset = datasets['test_real']
    test_fake_dataset = datasets['test_fake']

    inference_dataset = ConcatDataset([test_real_dataset, test_fake_dataset])
    labels = [0] * len(test_real_dataset) + [1] * len(test_fake_dataset)
    inference_dataset.image_paths = (
        list(getattr(test_real_dataset, "image_paths", [])) +
        list(getattr(test_fake_dataset, "image_paths", []))
    )

    patch_sizes = [args.sample_size // (2 ** d) for d in args.patch_divisors]
    test_id = f"divs_{'-'.join(map(str, args.patch_divisors))}-statistics_{len(args.statistics)}"
    report_path = args.report_path or os.path.join(args.output_dir, "realstats_report.json")

    if logger:
        logger.log_params(vars(args))
        logger.log_param("patch_sizes", patch_sizes)
        logger.log_param("test_id", test_id)
        logger.log_param("noise_seeding", noise_seeding)

    results = main_multiple_patch_test(
        reference_dataset=reference_dataset,
        inference_dataset=inference_dataset,
        batch_size=args.batch_size,
        threshold=args.threshold,
        patch_sizes=patch_sizes,
        statistics=args.statistics,
        ensemble_test=args.ensemble_test,
        max_workers=args.max_workers,
        num_data_workers=args.num_data_workers,
        output_dir=args.output_dir,
        pkl_dir=dataset_pkls_dir,
        return_logits=True,
        chi2_bins=args.chi2_bins,
        cdf_bins=args.cdf_bins,
        ks_pvalue_abs_threshold=args.ks_pvalue_abs_threshold,
        cremer_v_threshold=args.cremer_v_threshold,
        test_type=TestType.BOTH,
        logger=logger,
        seed=args.seed,
        preferred_statistics=args.preferred_statistics,
        realstats_config=realstats_config,
        noise_seeding=noise_seeding,
        report_path=None,
    )
    detector = results['detector']

    labels = np.asarray(labels)
    # Type-I error on the held-out real images, with an exact confidence interval.
    real_scores = results['pvalues'][labels == 0]
    heldout = fpr_summary(detector.decide(real_scores), alpha=realstats_config.alpha)
    heldout["name"] = "held-out real images"
    detector.report_.setdefault("real_image_checks", []).append(heldout)
    print(f"Held-out real images: FPR {heldout['fpr']:.4f} "
          f"(95% CI {heldout['ci_low']:.4f}-{heldout['ci_high']:.4f}) at alpha = {realstats_config.alpha}")

    balance_labels, balance_scores = balanced_testset(labels, results['scores'], random_state=42)
    fpr, tpr, _ = roc_curve(balance_labels, balance_scores)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(balance_labels, balance_scores)
    print(f"AUC {roc_auc:.4f}  AP {ap:.4f}")

    detector.report_["evaluation"] = {"AUC": float(roc_auc), "AP": float(ap)}
    detector.to_json(report_path)
    print(f"Report written to {report_path}")

    if logger:
        logger.log_metric("AUC", roc_auc)
        logger.log_metric("AP", ap)
        logger.log_metric("heldout_real_FPR", heldout["fpr"])
        logger.log_metric("heldout_real_FPR_ci_high", heldout["ci_high"])
        logger.log_artifact(report_path)


def main():
    logger = mlflow if args.use_mlflow else None

    if logger:
        mlflow.set_experiment(args.experiment_id)
        with mlflow.start_run(run_name=args.run_id):
            args.output_dir = urlparse(mlflow.get_artifact_uri()).path
            os.makedirs(args.output_dir, exist_ok=True)
            run_pipeline(logger)
    else:
        os.makedirs(args.output_dir, exist_ok=True)
        run_pipeline(logger)


if __name__ == "__main__":
    main()
