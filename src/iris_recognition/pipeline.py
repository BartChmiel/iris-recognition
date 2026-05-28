from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import EncodingConfig, NormalizationConfig
from .dataset import IrisSample
from .encoding import IrisCode, encode_iris
from .normalization import normalize_iris
from .segmentation import SegmentationResult, read_gray, segment_iris


@dataclass(frozen=True)
class ProcessedSample:
    sample: IrisSample
    segmentation: SegmentationResult
    normalized: np.ndarray
    normalized_mask: np.ndarray
    code: IrisCode


def process_sample(
    sample: IrisSample,
    normalization_config: NormalizationConfig = NormalizationConfig(),
    encoding_config: EncodingConfig = EncodingConfig(),
) -> ProcessedSample:
    gray = read_gray(Path(sample.path))
    segmentation = segment_iris(gray)
    normalized, normalized_mask = normalize_iris(gray, segmentation, config=normalization_config)
    code = encode_iris(normalized, normalized_mask, config=encoding_config)
    return ProcessedSample(
        sample=sample,
        segmentation=segmentation,
        normalized=normalized,
        normalized_mask=normalized_mask,
        code=code,
    )

