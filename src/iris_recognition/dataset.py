from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import random
import re
from typing import Iterable

from .config import IMAGE_EXTENSIONS


CASIA_THOUSAND_NAME_RE = re.compile(r"S5(?P<subject>\d{3})(?P<eye>[LR])(?P<index>\d{2})", re.IGNORECASE)


@dataclass(frozen=True)
class IrisSample:
    path: Path
    subject_id: str
    eye: str | None
    image_id: str

    @property
    def user_id(self) -> str:
        return f"{self.subject_id}_{self.eye}" if self.eye else self.subject_id

    @property
    def physical_subject_id(self) -> str:
        return self.subject_id

    def to_json(self) -> dict:
        data = asdict(self)
        data["path"] = project_relative_path(self.path)
        return data

    @staticmethod
    def from_json(data: dict) -> "IrisSample":
        return IrisSample(
            path=Path(data["path"]),
            subject_id=str(data["subject_id"]),
            eye=data.get("eye"),
            image_id=str(data.get("image_id", "")),
        )


@dataclass(frozen=True)
class SubjectSplit:
    subject_id: str
    enrollment: list[IrisSample]
    validation: list[IrisSample]
    test: list[IrisSample]

    def to_json(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "enrollment": [sample.to_json() for sample in self.enrollment],
            "validation": [sample.to_json() for sample in self.validation],
            "test": [sample.to_json() for sample in self.test],
        }

    @staticmethod
    def from_json(data: dict) -> "SubjectSplit":
        return SubjectSplit(
            subject_id=str(data["subject_id"]),
            enrollment=[IrisSample.from_json(item) for item in data["enrollment"]],
            validation=[IrisSample.from_json(item) for item in data["validation"]],
            test=[IrisSample.from_json(item) for item in data["test"]],
        )


@dataclass(frozen=True)
class DatasetSplit:
    enrolled: list[SubjectSplit]
    impostors: list[SubjectSplit]
    metadata: dict

    def to_json(self) -> dict:
        return {
            "metadata": self.metadata,
            "enrolled": [item.to_json() for item in self.enrolled],
            "impostors": [item.to_json() for item in self.impostors],
        }

    @staticmethod
    def from_json(data: dict) -> "DatasetSplit":
        return DatasetSplit(
            metadata=data.get("metadata", {}),
            enrolled=[SubjectSplit.from_json(item) for item in data["enrolled"]],
            impostors=[SubjectSplit.from_json(item) for item in data["impostors"]],
        )


def discover_samples(data_root: Path, eye: str | None = "R") -> list[IrisSample]:
    data_root = data_root.expanduser().resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_root}")

    samples: list[IrisSample] = []
    for path in sorted(data_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        sample = parse_sample_path(path, data_root)
        if eye and sample.eye and sample.eye.upper() != eye.upper():
            continue
        samples.append(sample)
    return samples


def parse_sample_path(path: Path, data_root: Path | None = None) -> IrisSample:
    data_root = data_root or path.anchor
    relative = path.relative_to(data_root) if data_root and path.is_relative_to(data_root) else path
    parts = list(relative.parts)
    stem = path.stem

    match = CASIA_THOUSAND_NAME_RE.search(stem)
    if match:
        return IrisSample(
            path=path,
            subject_id=match.group("subject"),
            eye=match.group("eye").upper(),
            image_id=match.group("index"),
        )

    eye = None
    for part in reversed(parts[:-1]):
        if part.upper() in {"L", "R", "LEFT", "RIGHT"}:
            eye = "L" if part.upper().startswith("L") else "R"
            break

    subject_id = None
    for part in parts[:-1]:
        if re.fullmatch(r"\d{1,5}", part):
            subject_id = part.zfill(3)
            break
    if subject_id is None and len(parts) >= 2:
        subject_id = parts[-2]
    if subject_id is None:
        subject_id = stem

    image_id_match = re.search(r"(\d+)$", stem)
    image_id = image_id_match.group(1) if image_id_match else stem
    return IrisSample(path=path, subject_id=str(subject_id), eye=eye, image_id=image_id)


def group_by_subject(samples: Iterable[IrisSample]) -> dict[str, list[IrisSample]]:
    grouped: dict[str, list[IrisSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.user_id, []).append(sample)
    for subject_samples in grouped.values():
        subject_samples.sort(key=lambda item: (item.eye or "", item.image_id, str(item.path)))
    return grouped


def create_dataset_split(
    samples: list[IrisSample],
    users: int,
    impostors: int,
    enroll_count: int,
    validation_count: int,
    test_count: int,
    seed: int = 42,
    eye: str | None = "R",
    disjoint_physical_subjects: bool = True,
) -> DatasetSplit:
    grouped = group_by_subject(samples)
    rng = random.Random(seed)

    min_enrolled = enroll_count + validation_count + test_count
    min_impostor = validation_count + test_count

    enrolled_candidates = [subject for subject, items in grouped.items() if len(items) >= min_enrolled]
    impostor_candidates = [subject for subject, items in grouped.items() if len(items) >= min_impostor]
    rng.shuffle(enrolled_candidates)

    if disjoint_physical_subjects:
        enrolled_subjects = _take_disjoint_subjects(enrolled_candidates, grouped, users, rng)
    else:
        enrolled_subjects = enrolled_candidates[:users]

    if len(enrolled_subjects) < users:
        raise ValueError(
            f"Not enough users with at least {min_enrolled} images. "
            f"Found {len(enrolled_subjects)}, required {users}."
        )

    enrolled_subject_set = set(enrolled_subjects)
    enrolled_physical_set = {_physical_id(subject, grouped) for subject in enrolled_subjects}
    remaining_impostors = [
        subject
        for subject in impostor_candidates
        if subject not in enrolled_subject_set
        and (not disjoint_physical_subjects or _physical_id(subject, grouped) not in enrolled_physical_set)
    ]
    rng.shuffle(remaining_impostors)
    if disjoint_physical_subjects:
        impostor_subjects = _take_disjoint_subjects(remaining_impostors, grouped, impostors, rng)
    else:
        impostor_subjects = remaining_impostors[:impostors]

    if len(impostor_subjects) < impostors:
        raise ValueError(
            f"Not enough out-of-system people with at least {min_impostor} images. "
            f"Found {len(impostor_subjects)}, required {impostors}."
        )

    def take_subject(subject: str, needs_enrollment: bool) -> SubjectSplit:
        items = grouped[subject][:]
        rng.shuffle(items)
        if needs_enrollment:
            enrollment = sorted(items[:enroll_count], key=lambda item: str(item.path))
            offset = enroll_count
        else:
            enrollment = []
            offset = 0
        validation = sorted(items[offset : offset + validation_count], key=lambda item: str(item.path))
        test = sorted(
            items[offset + validation_count : offset + validation_count + test_count],
            key=lambda item: str(item.path),
        )
        return SubjectSplit(subject_id=subject, enrollment=enrollment, validation=validation, test=test)

    metadata = {
        "users": users,
        "impostors": impostors,
        "enroll_count": enroll_count,
        "validation_count": validation_count,
        "test_count": test_count,
        "seed": seed,
        "eye": eye,
        "disjoint_physical_subjects": disjoint_physical_subjects,
        "total_samples_seen": len(samples),
        "total_subjects_seen": len(grouped),
    }
    return DatasetSplit(
        enrolled=[take_subject(subject, True) for subject in enrolled_subjects],
        impostors=[take_subject(subject, False) for subject in impostor_subjects],
        metadata=metadata,
    )


def _physical_id(subject: str, grouped: dict[str, list[IrisSample]]) -> str:
    samples = grouped.get(subject, [])
    if not samples:
        return subject.split("_")[0]
    return samples[0].physical_subject_id


def _take_disjoint_subjects(
    candidates: list[str],
    grouped: dict[str, list[IrisSample]],
    limit: int,
    rng: random.Random,
) -> list[str]:
    selected: list[str] = []
    used_physical: set[str] = set()
    candidates = candidates[:]
    rng.shuffle(candidates)
    for subject in candidates:
        physical_id = _physical_id(subject, grouped)
        if physical_id in used_physical:
            continue
        selected.append(subject)
        used_physical.add(physical_id)
        if len(selected) == limit:
            break
    return selected


def project_relative_path(path: Path | str) -> str:
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def save_split(split: DatasetSplit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_json(), indent=2), encoding="utf-8")


def load_split(path: Path) -> DatasetSplit:
    return DatasetSplit.from_json(json.loads(path.read_text(encoding="utf-8")))
