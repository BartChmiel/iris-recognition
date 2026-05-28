from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import IrisSample
from .encoding import code_preview
from .pipeline import process_sample
from .segmentation import draw_segmentation, read_gray


def save_debug_images(sample: IrisSample, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    processed = process_sample(sample)
    gray = read_gray(sample.path)

    overlay = draw_segmentation(gray, processed.segmentation)
    normalized = processed.normalized
    mask = (processed.normalized_mask.astype(np.uint8) * 255)
    code = code_preview(processed.code)

    outputs = {
        "segmentation": output_dir / "01_segmentation.png",
        "normalized": output_dir / "02_normalized.png",
        "mask": output_dir / "03_mask.png",
        "code": output_dir / "04_iris_code.png",
    }
    cv2.imwrite(str(outputs["segmentation"]), overlay)
    cv2.imwrite(str(outputs["normalized"]), normalized)
    cv2.imwrite(str(outputs["mask"]), mask)
    cv2.imwrite(str(outputs["code"]), code)
    return {key: str(value) for key, value in outputs.items()}

