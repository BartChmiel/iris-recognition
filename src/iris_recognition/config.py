from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class NormalizationConfig:
    radial_resolution: int = 48
    angular_resolution: int = 384


@dataclass(frozen=True)
class EncodingConfig:
    gabor_kernel_size: int = 21
    sigma: float = 4.5
    wavelength: float = 12.0
    gamma: float = 0.5
    orientations: tuple[float, ...] = (0.0, 1.57079632679)
    phases: tuple[float, ...] = (0.0, 1.57079632679)
    ordinal_offsets: tuple[tuple[int, int], ...] = ((0, 2), (0, 4), (2, 0), (4, 0), (2, 2), (-2, 2))
    min_valid_fraction: float = 0.35


@dataclass(frozen=True)
class MatchingConfig:
    max_shift: int = 10
    shift_step: int = 2


@dataclass(frozen=True)
class ExperimentConfig:
    users: int = 100
    impostors: int = 100
    eye: str | None = "R"
    enroll_count: int = 5
    validation_count: int = 2
    test_count: int = 3
    seed: int = 42
    thresholds: tuple[float, ...] = tuple(round(0.20 + i * 0.005, 3) for i in range(71))


@dataclass(frozen=True)
class ProjectPaths:
    data_root: Path
    output_dir: Path
