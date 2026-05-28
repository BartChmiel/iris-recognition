from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import EncodingConfig


@dataclass(frozen=True)
class IrisCode:
    bits: np.ndarray
    mask: np.ndarray

    @property
    def valid_fraction(self) -> float:
        return float(self.mask.mean()) if self.mask.size else 0.0


def encode_iris(
    normalized: np.ndarray,
    valid_mask: np.ndarray,
    config: EncodingConfig = EncodingConfig(),
) -> IrisCode:
    if normalized.ndim != 2:
        raise ValueError("Encoding expects a normalized 2D image.")

    prepared = _prepare_texture(normalized, valid_mask)
    responses: list[np.ndarray] = []
    response_masks: list[np.ndarray] = []

    for theta in config.orientations:
        for phase in config.phases:
            kernel = cv2.getGaborKernel(
                (config.gabor_kernel_size, config.gabor_kernel_size),
                config.sigma,
                theta,
                config.wavelength,
                config.gamma,
                phase,
                ktype=cv2.CV_32F,
            )
            kernel -= kernel.mean()
            denom = np.sum(np.abs(kernel))
            if denom > 0:
                kernel = kernel / denom
            response = cv2.filter2D(prepared, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
            responses.append(response >= 0.0)
            response_masks.append(_erode_mask(valid_mask, radius=config.gabor_kernel_size // 2))

    for dy, dx in config.ordinal_offsets:
        shifted = np.roll(prepared, shift=(dy, dx), axis=(0, 1))
        shifted_mask = np.roll(valid_mask, shift=(dy, dx), axis=(0, 1))
        ordinal_bit = prepared >= shifted
        ordinal_mask = valid_mask & shifted_mask
        if dy > 0:
            ordinal_mask[:dy, :] = False
        elif dy < 0:
            ordinal_mask[dy:, :] = False
        if dx > 0:
            ordinal_mask[:, :dx] = False
        elif dx < 0:
            ordinal_mask[:, dx:] = False
        responses.append(ordinal_bit)
        response_masks.append(_erode_mask(ordinal_mask, radius=2))

    bits = np.stack(responses, axis=2).astype(bool)
    mask = np.stack(response_masks, axis=2).astype(bool)
    return IrisCode(bits=bits, mask=mask)


def _prepare_texture(normalized: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    image = normalized.astype(np.float32)
    if valid_mask.any():
        valid_mean = float(image[valid_mask].mean())
    else:
        valid_mean = float(image.mean())
    image = np.where(valid_mask, image, valid_mean)

    image_u8 = np.clip(image, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
    image_u8 = clahe.apply(image_u8)
    image = image_u8.astype(np.float32)
    image -= image.mean(axis=1, keepdims=True)
    std = image.std(axis=1, keepdims=True)
    image /= np.maximum(std, 1.0)
    return image.astype(np.float32)


def _erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 1:
        return mask.astype(bool)
    kernel_size = max(3, radius)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


def code_preview(code: IrisCode) -> np.ndarray:
    """Return a compact 8-bit preview of the binary iris code."""
    bits = code.bits.astype(np.float32)
    mask = code.mask.astype(np.float32)
    if bits.ndim == 3:
        preview = bits.mean(axis=2)
        mask_preview = mask.mean(axis=2)
    else:
        preview = bits
        mask_preview = mask
    preview = np.where(mask_preview > 0, preview, 0.5)
    return np.clip(preview * 255.0, 0, 255).astype(np.uint8)
