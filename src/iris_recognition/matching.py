from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .config import MatchingConfig
from .encoding import IrisCode


@dataclass(frozen=True)
class Template:
    subject_id: str
    image_path: str
    code: IrisCode


@dataclass(frozen=True)
class MatchResult:
    subject_id: str | None
    distance: float
    template_path: str | None
    accepted: bool


@dataclass(frozen=True)
class PackedTemplateIndex:
    subjects: list[str]
    paths: list[str]
    shifts: list[int]
    bits_by_shift: dict[int, np.ndarray]
    masks_by_shift: dict[int, np.ndarray]


POPCOUNT_TABLE = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def masked_hamming_distance(
    probe: IrisCode,
    reference: IrisCode,
    config: MatchingConfig = MatchingConfig(),
) -> float:
    best = math.inf
    for shift in range(-config.max_shift, config.max_shift + 1, config.shift_step):
        shifted_bits = np.roll(reference.bits, shift=shift, axis=1)
        shifted_mask = np.roll(reference.mask, shift=shift, axis=1)
        common_mask = probe.mask & shifted_mask
        valid = int(common_mask.sum())
        if valid == 0:
            continue
        differences = np.logical_xor(probe.bits, shifted_bits) & common_mask
        distance = float(differences.sum() / valid)
        if distance < best:
            best = distance
    return best


def build_packed_index(
    templates: list[Template],
    config: MatchingConfig = MatchingConfig(),
) -> PackedTemplateIndex:
    shifts = list(range(-config.max_shift, config.max_shift + 1, config.shift_step))
    bits_by_shift: dict[int, np.ndarray] = {}
    masks_by_shift: dict[int, np.ndarray] = {}

    for shift in shifts:
        bits_rows = []
        mask_rows = []
        for template in templates:
            bits = np.roll(template.code.bits, shift=shift, axis=1)
            mask = np.roll(template.code.mask, shift=shift, axis=1)
            bits_rows.append(np.packbits(bits.reshape(-1)))
            mask_rows.append(np.packbits(mask.reshape(-1)))
        bits_by_shift[shift] = np.vstack(bits_rows)
        masks_by_shift[shift] = np.vstack(mask_rows)

    return PackedTemplateIndex(
        subjects=[template.subject_id for template in templates],
        paths=[template.image_path for template in templates],
        shifts=shifts,
        bits_by_shift=bits_by_shift,
        masks_by_shift=masks_by_shift,
    )


def identify_packed(probe: IrisCode, index: PackedTemplateIndex, threshold: float) -> MatchResult:
    probe_bits = np.packbits(probe.bits.reshape(-1))
    probe_mask = np.packbits(probe.mask.reshape(-1))

    best_distance = math.inf
    best_idx: int | None = None

    for shift in index.shifts:
        ref_bits = index.bits_by_shift[shift]
        ref_masks = index.masks_by_shift[shift]
        common = np.bitwise_and(ref_masks, probe_mask)
        valid = POPCOUNT_TABLE[common].sum(axis=1).astype(np.float32)
        comparable = valid > 0
        if not comparable.any():
            continue
        diff_bytes = np.bitwise_and(np.bitwise_xor(ref_bits, probe_bits), common)
        diff = POPCOUNT_TABLE[diff_bytes].sum(axis=1).astype(np.float32)
        distances = np.full(valid.shape, math.inf, dtype=np.float32)
        distances[comparable] = diff[comparable] / valid[comparable]
        idx = int(np.argmin(distances))
        distance = float(distances[idx])
        if distance < best_distance:
            best_distance = distance
            best_idx = idx

    if best_idx is None:
        return MatchResult(subject_id=None, distance=math.inf, template_path=None, accepted=False)

    accepted = best_distance <= threshold
    return MatchResult(
        subject_id=index.subjects[best_idx] if accepted else None,
        distance=best_distance,
        template_path=index.paths[best_idx],
        accepted=accepted,
    )


def identify(
    probe: IrisCode,
    templates: list[Template],
    threshold: float,
    config: MatchingConfig = MatchingConfig(),
) -> MatchResult:
    best_subject: str | None = None
    best_path: str | None = None
    best_distance = math.inf

    for template in templates:
        distance = masked_hamming_distance(probe, template.code, config=config)
        if distance < best_distance:
            best_distance = distance
            best_subject = template.subject_id
            best_path = template.image_path

    accepted = best_distance <= threshold
    return MatchResult(
        subject_id=best_subject if accepted else None,
        distance=best_distance,
        template_path=best_path,
        accepted=accepted,
    )


def nearest_subject(
    probe: IrisCode,
    templates: list[Template],
    config: MatchingConfig = MatchingConfig(),
) -> MatchResult:
    return identify(probe=probe, templates=templates, threshold=math.inf, config=config)
