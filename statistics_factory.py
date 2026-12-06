"""Registry of the candidate statistics of RealStats.

Every statistic is identified by a key and built on demand by a zero-argument factory.

* ``LatentNoiseCriterion_original``: the manifold-bias criterion of Brokman et al. (2025),
  read from a CSV of precomputed scores (``--latent_noise_csv``, the environment variable
  ``LATENT_NOISE_CRITERION_ORIGINAL_CSV``, or ``reproducibility/manifold_bias_criterion.csv``).
* ``RIGID.<BACKBONE>.<LEVEL>``: perturbation stability of a frozen vision encoder,
  ``cos(f(x), f(x + lambda * xi))`` with Gaussian noise ``xi`` of standard deviation ``lambda``.
  ``<LEVEL>`` encodes lambda: ``001`` = 0.001, ``01`` = 0.01, ``05`` = 0.05, ``10`` = 0.10,
  ..., ``100`` = 1.0.

The vision backbones are imported lazily, so path-based statistics (and the tests of the
statistical layer) do not require ``transformers``.

To add a statistic: implement it under ``processing/`` (a ``preprocess(images)`` method that
returns one scalar per image) and register a factory below, e.g.::

    STATISTIC_HISTOGRAMS["MYSTAT.05"] = lambda: MyStatistic(noise_level=0.05)
"""
from typing import Callable, Dict, Optional

from processing.manifold_bias_histogram import LatentNoiseCriterionOriginal

#: Noise levels of the RIGID statistics, keyed by the suffix used in statistic names.
NOISE_LEVELS: Dict[str, float] = {
    "001": 0.001, "01": 0.01, "05": 0.05, "10": 0.10, "20": 0.20,
    "30": 0.30, "50": 0.50, "75": 0.75, "100": 1.0,
}

#: RIGID backbones: key prefix -> (class in processing/rigid_histogram.py, extra arguments).
RIGID_BACKBONES: Dict[str, tuple] = {
    "RIGID.DINO": ("RIGIDDinoV2Histogram", {}),
    "RIGID.DINOV3.VITH16": ("RIGIDDinoV3Histogram", {"model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m"}),
    "RIGID.DINOV3.VITS16": ("RIGIDDinoV3Histogram", {"model_name": "facebook/dinov3-vits16-pretrain-lvd1689m"}),
    "RIGID.DINOV3.CONVNEXTSMALL": ("RIGIDDinoV3Histogram", {"model_name": "facebook/dinov3-convnext-small-pretrain-lvd1689m"}),
    "RIGID.BEIT": ("RIGIDBEiTHistogram", {}),
    "RIGID.CLIP": ("RIGIDOpenCLIPHistogram", {}),          # OpenCLIP ViT-H
    "RIGID.CLIPOPENAI": ("RIGIDOpenAICLIPHistogram", {}),  # OpenAI CLIP ViT-L/14
    "RIGID.CONVNEXT": ("RIGIDConvNeXtHistogram", {}),
    "RIGID.RESNET": ("RIGIDResNet50Histogram", {}),
}


def _rigid_factory(class_name: str, **kwargs) -> Callable[[], object]:
    def factory():
        from processing import rigid_histogram  # imported lazily: needs torch and transformers

        return getattr(rigid_histogram, class_name)(**kwargs)

    return factory


STATISTIC_HISTOGRAMS: Dict[str, Callable[[], object]] = {
    # Paper statistics
    "LatentNoiseCriterion_original": lambda: LatentNoiseCriterionOriginal(),
}
for _prefix, (_cls, _kwargs) in RIGID_BACKBONES.items():
    for _suffix, _level in NOISE_LEVELS.items():
        STATISTIC_HISTOGRAMS[f"{_prefix}.{_suffix}"] = _rigid_factory(_cls, noise_level=_level, **_kwargs)


def get_histogram_generator(statistic: str) -> Optional[object]:
    """Instantiate the statistic registered under ``statistic``.

    Raises
    ------
    KeyError
        If no statistic is registered under that name.
    """
    try:
        factory = STATISTIC_HISTOGRAMS[statistic]
    except KeyError:
        raise KeyError(f"unknown statistic {statistic!r}; registered statistics: {sorted(STATISTIC_HISTOGRAMS)}") from None
    return factory()
