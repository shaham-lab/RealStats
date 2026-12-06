"""Held-out calibration of a released RealStats statistic, on CPU, from the CSVs in this folder.

Which error terms matter in practice? With a single statistic there is no dependence error,
so the false positive rate (FPR) can deviate from alpha only through ECDF estimation and
real-distribution shift. This script uses the manifold-bias criterion released with RealStats
(``manifold_bias_criterion.csv``), the 27,868 reference real images
(``reference_real_paths.csv``) and the 65,028 held-out real images (``test_real_paths.csv``),
which are random parts of the same mixture of sources, and reports:

1. **No shift.** The FPR on all held-out images, which follow the reference mixture, against
   the nominal level and the finite-sample guarantee (Theorem 2 with K = 1). The ECDF error is
   negligible at this reference-set size (FPR 0.0497 at alpha = 0.05).
2. **Shift.** The FPR on the held-out images of each source separately (0.016 to 0.27 at
   alpha = 0.05): calibration on the mixture is an average over sources, so a deployment
   domain that resembles one source can be far from the nominal level.
3. **Checking a domain is cheap.** The number of real images from a deployment domain that
   certify its FPR to be at most 1.5 alpha (304 at alpha = 0.05).
4. The v1 histogram CDF (400 bins) next to the exact ECDF.

Usage::

    python reproducibility/heldout_calibration.py                 # all of the above
    python reproducibility/heldout_calibration.py --json out.json  # also save the numbers

Runs in about ten seconds and needs only numpy, scipy and pandas.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from realstats import BinnedCDF, EmpiricalCDF  # noqa: E402
from realstats import guarantees as G  # noqa: E402
from realstats.diagnostics import clopper_pearson, images_to_certify  # noqa: E402

#: The real images of CNNSpot's IMLE test set are, for the most part, those of its CRN test set.
DUPLICATE_SOURCES = {"CNNSpot_test/imle": "CNNSpot_test/crn"}


def load(folder):
    scores = pd.read_csv(os.path.join(folder, "manifold_bias_criterion.csv"), usecols=["image_path", "criterion"])
    lookup = dict(zip(scores["image_path"], scores["criterion"]))

    def values(csv_name):
        df = pd.read_csv(os.path.join(folder, csv_name))
        keys = "data/RealStatsDataset/" + df["dataset_name"].astype(str) + "/" + df["path"].astype(str)
        source = df["dataset_name"].astype(str) + "/" + df["path"].astype(str).str.split("/").str[0]
        return np.array([lookup[k] for k in keys], dtype=np.float64), source.to_numpy()

    S, _ = values("reference_real_paths.csv")
    T, source = values("test_real_paths.csv")
    return S, T, source


def rate(rejected):
    k, n = int(np.sum(rejected)), int(np.size(rejected))
    lo, hi = clopper_pearson(k, n)
    return {"fpr": k / n, "ci_low": lo, "ci_high": hi, "n_images": n, "n_flagged": k}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", default=HERE, help="folder with the three CSV files (default: this folder)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.01, 0.001])
    ap.add_argument("--delta", type=float, default=0.05, help="confidence parameter of the guarantee")
    ap.add_argument("--ties", default="randomize", choices=["randomize", "conservative", "plugin"],
                    help="tie handling of the exact ECDF (the paper used plugin; 121 reference values are tied)")
    ap.add_argument("--min_images", type=int, default=700, help="smallest source to report")
    ap.add_argument("--json", default=None, help="optional path of a JSON file with all numbers")
    args = ap.parse_args()

    S, T, source = load(args.folder)
    n = S.size
    cdf = EmpiricalCDF(S, name="manifold bias")
    p = cdf.pvalues(T, ties=args.ties, rng=np.random.default_rng(0))
    p_binned = BinnedCDF(S, bins=400).pvalues(T)
    out = {"n_reference": n, "n_heldout": int(T.size), "tied_reference_values": cdf.n_tied, "pooled": [], "by_source": {}}

    print(f"Reference images: {n:,} ({cdf.n_tied} tied values); held-out real images: {T.size:,}\n")
    print("1. No shift: all held-out images (same mixture of sources as the reference images)")
    print("   alpha   FPR (95% CI)                 v1 400-bin FPR   guarantee (Theorem 2, K = 1)")
    for a in args.alphas:
        r = rate(p <= a)
        r.update(alpha=a, fpr_binned=float(np.mean(p_binned <= a)), guarantee=G.theorem2_fpr_bound(n, 1, a, args.delta),
                 ecdf_error=G.rho_n(n, 1, a, args.delta))
        out["pooled"].append(r)
        print(f"   {a:<7} {r['fpr']:.4f} ({r['ci_low']:.4f}-{r['ci_high']:.4f})      {r['fpr_binned']:.4f}           "
              f"{r['guarantee']:.4f}  (ECDF error <= {r['ecdf_error']:.4f})")

    a = 0.05
    print(f"\n2. Shift: one source at a time, alpha = {a} (sources with at least {args.min_images} held-out images)")
    print("   source                           images   FPR (95% CI)")
    sources, counts = np.unique(source, return_counts=True)
    rows = []
    for s, c in zip(sources, counts):
        if c < args.min_images:
            continue
        r = rate(p[source == s] <= a)
        rows.append((r["fpr"], s, c, r))
    for fpr, s, c, r in sorted(rows, reverse=True):
        note = f"  (shares most images with {DUPLICATE_SOURCES[s]})" if s in DUPLICATE_SOURCES else ""
        print(f"   {s:<32} {c:>6,}   {fpr:.4f} ({r['ci_low']:.4f}-{r['ci_high']:.4f}){note}")
        out["by_source"][s] = r
    fprs = [r[0] for r in rows]
    print(f"   range: {min(fprs):.3f} to {max(fprs):.3f}, against an ECDF error of at most "
          f"{G.rho_n(n, 1, a, args.delta):.4f}: the deviations are due to shift.")

    print("\n3. Real images from a deployment domain that certify FPR <= 1.5 alpha (95% confidence),")
    print("   provided that at most a fraction alpha of them is flagged:")
    out["images_to_certify"] = {}
    for a in args.alphas:
        m = images_to_certify(a, slack=0.5)
        out["images_to_certify"][str(a)] = m
        print(f"   alpha = {a:<6} {m:>7,} images")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nNumbers written to {args.json}")


if __name__ == "__main__":
    main()
