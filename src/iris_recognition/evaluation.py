from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
from statistics import mean
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from .config import EncodingConfig, MatchingConfig, NormalizationConfig
from .dataset import DatasetSplit, IrisSample, project_relative_path
from .matching import PackedTemplateIndex, Template, build_packed_index, identify_packed
from .pipeline import process_sample


METRIC_DIGITS = 4


@dataclass(frozen=True)
class ProbePrediction:
    split_name: str
    expected_subject: str | None
    path: str
    nearest_subject: str | None
    nearest_distance: float
    decided_subject: str | None
    accepted: bool
    correct: bool
    segmentation_ok: bool
    valid_fraction: float
    error: str = ""

    def as_row(self) -> dict:
        return {
            "split": self.split_name,
            "expected_subject": self.expected_subject or "",
            "path": self.path,
            "nearest_subject": self.nearest_subject or "",
            "nearest_distance": _format_float(self.nearest_distance),
            "decided_subject": self.decided_subject or "",
            "accepted": int(self.accepted),
            "correct": int(self.correct),
            "segmentation_ok": int(self.segmentation_ok),
            "valid_fraction": _format_float(self.valid_fraction),
            "error": self.error,
        }


@dataclass(frozen=True)
class ThresholdMetrics:
    threshold: float
    closed_set_accuracy: float
    open_set_accuracy: float
    far: float
    frr: float
    misidentification_rate: float
    genuine_count: int
    impostor_count: int

    def as_row(self) -> dict:
        return {
            "threshold": _format_float(self.threshold),
            "closed_set_accuracy": _format_float(self.closed_set_accuracy),
            "open_set_accuracy": _format_float(self.open_set_accuracy),
            "FAR": _format_float(self.far),
            "FRR": _format_float(self.frr),
            "misidentification_rate": _format_float(self.misidentification_rate),
            "genuine_count": self.genuine_count,
            "impostor_count": self.impostor_count,
        }

    def as_summary(self) -> dict:
        return {
            "threshold": _round_float(self.threshold),
            "closed_set_accuracy": _round_float(self.closed_set_accuracy),
            "open_set_accuracy": _round_float(self.open_set_accuracy),
            "FAR": _round_float(self.far),
            "FRR": _round_float(self.frr),
            "misidentification_rate": _round_float(self.misidentification_rate),
            "genuine_count": self.genuine_count,
            "impostor_count": self.impostor_count,
        }


def run_evaluation(
    split: DatasetSplit,
    output_dir: Path,
    thresholds: Iterable[float],
    normalization_config: NormalizationConfig = NormalizationConfig(),
    encoding_config: EncodingConfig = EncodingConfig(),
    matching_config: MatchingConfig = MatchingConfig(),
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    templates, enroll_errors = build_templates(split, normalization_config, encoding_config)
    if not templates:
        raise RuntimeError("No user templates could be created.")
    template_index = build_packed_index(templates, matching_config)

    validation_base = score_probes(
        split=split,
        template_index=template_index,
        split_name="validation",
        threshold=math.inf,
        normalization_config=normalization_config,
        encoding_config=encoding_config,
        matching_config=matching_config,
    )
    threshold_metrics = [compute_metrics(validation_base, threshold) for threshold in thresholds]
    best_threshold = choose_threshold(threshold_metrics)

    validation_predictions = apply_threshold(validation_base, best_threshold)
    test_base = score_probes(
        split=split,
        template_index=template_index,
        split_name="test",
        threshold=math.inf,
        normalization_config=normalization_config,
        encoding_config=encoding_config,
        matching_config=matching_config,
    )
    test_predictions = apply_threshold(test_base, best_threshold)

    validation_summary = compute_metrics(validation_base, best_threshold)
    test_summary = compute_metrics(test_base, best_threshold)

    write_csv(output_dir / "thresholds_validation.csv", [item.as_row() for item in threshold_metrics])
    write_csv(output_dir / "predictions_validation.csv", [item.as_row() for item in validation_predictions])
    write_csv(output_dir / "predictions_test.csv", [item.as_row() for item in test_predictions])
    write_csv(output_dir / "enrollment_errors.csv", enroll_errors)
    plot_far_frr(threshold_metrics, output_dir / "far_frr.png")
    plot_distance_distribution(test_predictions, best_threshold, output_dir / "distance_distribution_test.png")

    summary = {
        "best_threshold": _round_float(best_threshold),
        "templates_count": len(templates),
        "enrollment_errors": len(enroll_errors),
        "split_metadata": split.metadata,
        "validation": validation_summary.as_summary(),
        "test": test_summary.as_summary(),
        "notes": [
            "The threshold was selected on the validation set.",
            "The final test uses the same threshold without further tuning.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_markdown(output_dir / "summary.md", summary)
    return summary


def build_templates(
    split: DatasetSplit,
    normalization_config: NormalizationConfig,
    encoding_config: EncodingConfig,
) -> tuple[list[Template], list[dict]]:
    templates: list[Template] = []
    errors: list[dict] = []
    enrollment_samples: list[tuple[str, IrisSample]] = []
    for subject in split.enrolled:
        for sample in subject.enrollment:
            enrollment_samples.append((subject.subject_id, sample))

    for subject_id, sample in tqdm(enrollment_samples, desc="Enrollment", unit="img"):
        try:
            processed = process_sample(sample, normalization_config, encoding_config)
            if processed.code.valid_fraction < encoding_config.min_valid_fraction:
                raise ValueError(f"Valid code fraction is too low: {processed.code.valid_fraction:.3f}")
            templates.append(Template(subject_id=subject_id, image_path=project_relative_path(sample.path), code=processed.code))
        except Exception as exc:  # noqa: BLE001 - experiment errors are written to CSV
            errors.append({"subject_id": subject_id, "path": project_relative_path(sample.path), "error": str(exc)})
    return templates, errors


def score_probes(
    split: DatasetSplit,
    template_index: PackedTemplateIndex,
    split_name: str,
    threshold: float,
    normalization_config: NormalizationConfig,
    encoding_config: EncodingConfig,
    matching_config: MatchingConfig,
) -> list[ProbePrediction]:
    probes: list[tuple[str | None, IrisSample]] = []
    for subject in split.enrolled:
        samples = subject.validation if split_name == "validation" else subject.test
        probes.extend((subject.subject_id, sample) for sample in samples)
    for subject in split.impostors:
        samples = subject.validation if split_name == "validation" else subject.test
        probes.extend((None, sample) for sample in samples)

    predictions: list[ProbePrediction] = []
    for expected_subject, sample in tqdm(probes, desc=f"Scoring {split_name}", unit="img"):
        try:
            processed = process_sample(sample, normalization_config, encoding_config)
            if processed.code.valid_fraction < encoding_config.min_valid_fraction:
                raise ValueError(f"Valid code fraction is too low: {processed.code.valid_fraction:.3f}")
            nearest = identify_packed(processed.code, template_index, threshold=math.inf)
            decision = identify_packed(processed.code, template_index, threshold=threshold)
            correct = _is_correct(expected_subject, decision.subject_id, decision.accepted)
            predictions.append(
                ProbePrediction(
                    split_name=split_name,
                    expected_subject=expected_subject,
                    path=project_relative_path(sample.path),
                    nearest_subject=nearest.subject_id,
                    nearest_distance=nearest.distance,
                    decided_subject=decision.subject_id,
                    accepted=decision.accepted,
                    correct=correct,
                    segmentation_ok=processed.segmentation.ok,
                    valid_fraction=processed.code.valid_fraction,
                )
            )
        except Exception as exc:  # noqa: BLE001
            predictions.append(
                ProbePrediction(
                    split_name=split_name,
                    expected_subject=expected_subject,
                    path=project_relative_path(sample.path),
                    nearest_subject=None,
                    nearest_distance=math.inf,
                    decided_subject=None,
                    accepted=False,
                    correct=expected_subject is None,
                    segmentation_ok=False,
                    valid_fraction=0.0,
                    error=str(exc),
                )
            )
    return predictions


def apply_threshold(predictions: list[ProbePrediction], threshold: float) -> list[ProbePrediction]:
    decided: list[ProbePrediction] = []
    for prediction in predictions:
        accepted = prediction.nearest_distance <= threshold
        decided_subject = prediction.nearest_subject if accepted else None
        correct = _is_correct(prediction.expected_subject, decided_subject, accepted)
        decided.append(
            ProbePrediction(
                split_name=prediction.split_name,
                expected_subject=prediction.expected_subject,
                path=prediction.path,
                nearest_subject=prediction.nearest_subject,
                nearest_distance=prediction.nearest_distance,
                decided_subject=decided_subject,
                accepted=accepted,
                correct=correct,
                segmentation_ok=prediction.segmentation_ok,
                valid_fraction=prediction.valid_fraction,
                error=prediction.error,
            )
        )
    return decided


def compute_metrics(predictions: list[ProbePrediction], threshold: float) -> ThresholdMetrics:
    decided = apply_threshold(predictions, threshold)
    genuine = [item for item in decided if item.expected_subject is not None and not item.error]
    impostors = [item for item in decided if item.expected_subject is None and not item.error]

    closed_correct = [
        item for item in genuine if item.nearest_subject == item.expected_subject and math.isfinite(item.nearest_distance)
    ]
    closed_set_accuracy = _safe_ratio(len(closed_correct), len(genuine))

    genuine_rejected = [item for item in genuine if not item.accepted]
    genuine_misidentified = [
        item for item in genuine if item.accepted and item.decided_subject != item.expected_subject
    ]
    impostor_accepted = [item for item in impostors if item.accepted]
    correct = [item for item in decided if item.correct and not item.error]

    return ThresholdMetrics(
        threshold=threshold,
        closed_set_accuracy=closed_set_accuracy,
        open_set_accuracy=_safe_ratio(len(correct), len(genuine) + len(impostors)),
        far=_safe_ratio(len(impostor_accepted), len(impostors)),
        frr=_safe_ratio(len(genuine_rejected), len(genuine)),
        misidentification_rate=_safe_ratio(len(genuine_misidentified), len(genuine)),
        genuine_count=len(genuine),
        impostor_count=len(impostors),
    )


def choose_threshold(metrics: list[ThresholdMetrics]) -> float:
    if not metrics:
        raise ValueError("No threshold metrics were provided.")
    def score(item: ThresholdMetrics) -> tuple[float, float, float]:
        return (
            item.open_set_accuracy,
            -item.far,
            -(item.frr + item.misidentification_rate),
        )

    best_score = max(score(item) for item in metrics)
    candidates = [item.threshold for item in metrics if score(item) == best_score]
    return candidates[len(candidates) // 2]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(path: Path, summary: dict) -> None:
    validation = summary["validation"]
    test = summary["test"]
    lines = [
        "# Final Results",
        "",
        f"Selected Hamming distance threshold: `{_format_float(summary['best_threshold'])}`.",
        "",
        "| Metric | Validation | Test |",
        "| --- | ---: | ---: |",
        f"| Closed-set accuracy | {_format_float(validation['closed_set_accuracy'])} | {_format_float(test['closed_set_accuracy'])} |",
        f"| Open-set accuracy | {_format_float(validation['open_set_accuracy'])} | {_format_float(test['open_set_accuracy'])} |",
        f"| FAR | {_format_float(validation['FAR'])} | {_format_float(test['FAR'])} |",
        f"| FRR | {_format_float(validation['FRR'])} | {_format_float(test['FRR'])} |",
        f"| Misidentification rate | {_format_float(validation['misidentification_rate'])} | {_format_float(test['misidentification_rate'])} |",
        "",
        f"Templates created: `{summary['templates_count']}`.",
        f"Enrollment errors: `{summary['enrollment_errors']}`.",
        "",
        "The threshold was selected on the validation set. The test set was evaluated once using that threshold.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_far_frr(metrics: list[ThresholdMetrics], path: Path) -> None:
    if not metrics:
        return
    thresholds = [item.threshold for item in metrics]
    far = [item.far for item in metrics]
    frr = [item.frr for item in metrics]
    open_acc = [item.open_set_accuracy for item in metrics]

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, far, label="FAR")
    plt.plot(thresholds, frr, label="FRR")
    plt.plot(thresholds, open_acc, label="Open-set accuracy")
    plt.xlabel("Hamming distance threshold")
    plt.ylabel("Metric value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_distance_distribution(predictions: list[ProbePrediction], threshold: float, path: Path) -> None:
    genuine = [
        item.nearest_distance
        for item in predictions
        if item.expected_subject is not None and not item.error and math.isfinite(item.nearest_distance)
    ]
    impostors = [
        item.nearest_distance
        for item in predictions
        if item.expected_subject is None and not item.error and math.isfinite(item.nearest_distance)
    ]
    if not genuine or not impostors:
        return

    plt.figure(figsize=(8, 5))
    bins = np.linspace(0.0, 0.6, 31)
    plt.hist(genuine, bins=bins, alpha=0.65, label="Enrolled users")
    plt.hist(impostors, bins=bins, alpha=0.65, label="Out-of-system people")
    plt.axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold = {threshold:.3f}")
    plt.xlabel("Minimum Hamming distance")
    plt.ylabel("Sample count")
    plt.title("Distance distribution for test samples")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _is_correct(expected_subject: str | None, decided_subject: str | None, accepted: bool) -> bool:
    if expected_subject is None:
        return not accepted
    return accepted and decided_subject == expected_subject


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _format_float(value: float, digits: int = METRIC_DIGITS) -> str:
    if not math.isfinite(float(value)):
        return "inf"
    return f"{float(value):.{digits}f}"


def _round_float(value: float, digits: int = METRIC_DIGITS) -> float:
    if not math.isfinite(float(value)):
        return value
    return round(float(value), digits)
