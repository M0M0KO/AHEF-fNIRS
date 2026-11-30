"""Subject-level LOSO split loading and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LosoFold:
    """One subject-independent fold from a split manifest."""

    fold_id: str
    test_subject: str
    train_subjects: tuple[str, ...]
    train_records: tuple[str, ...]
    test_records: tuple[str, ...]

    @property
    def index_label(self) -> str:
        return self.fold_id.replace("/", "_").replace("\\", "_")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "test_subject": self.test_subject,
            "train_subjects": list(self.train_subjects),
            "train_records": list(self.train_records),
            "test_records": list(self.test_records),
        }


@dataclass(frozen=True)
class LosoSplit:
    """A complete LOSO split manifest."""

    dataset: str
    split_type: str
    subjects: tuple[str, ...]
    folds: tuple[LosoFold, ...]
    path: Path

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "split_type": self.split_type,
            "subjects": list(self.subjects),
            "n_folds": self.n_folds,
            "path": str(self.path),
        }


def _require_list(payload: dict[str, Any], key: str, source: Path) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{source} missing list field {key}")
    return value


def _parse_fold(item: dict[str, Any], source: Path) -> LosoFold:
    if not isinstance(item, dict):
        raise ValueError(f"{source} contains a non-object fold entry")
    required = ("fold_id", "test_subject", "train_subjects", "train_records", "test_records")
    missing = [key for key in required if key not in item]
    if missing:
        raise ValueError(f"{source} fold missing fields: {missing}")

    train_subjects = tuple(str(value) for value in item["train_subjects"])
    train_records = tuple(str(value) for value in item["train_records"])
    test_records = tuple(str(value) for value in item["test_records"])
    test_subject = str(item["test_subject"])
    if test_subject in train_subjects:
        raise ValueError(f"{source} fold {item['fold_id']} leaks test subject into train_subjects")
    if not train_records:
        raise ValueError(f"{source} fold {item['fold_id']} has no train_records")
    if not test_records:
        raise ValueError(f"{source} fold {item['fold_id']} has no test_records")

    return LosoFold(
        fold_id=str(item["fold_id"]),
        test_subject=test_subject,
        train_subjects=train_subjects,
        train_records=train_records,
        test_records=test_records,
    )


def load_loso_split(path: str | Path) -> LosoSplit:
    """Load and validate a subject-level LOSO split manifest."""

    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    dataset = str(payload.get("dataset", ""))
    split_type = str(payload.get("split_type", ""))
    if split_type != "subject_level_loso":
        raise ValueError(f"{source} split_type must be subject_level_loso, got {split_type!r}")

    subjects = tuple(str(value) for value in _require_list(payload, "subjects", source))
    folds = tuple(_parse_fold(item, source) for item in _require_list(payload, "folds", source))
    if len(folds) != int(payload.get("n_folds", len(folds))):
        raise ValueError(f"{source} n_folds does not match folds length")
    if set(fold.test_subject for fold in folds) != set(subjects):
        raise ValueError(f"{source} fold test subjects do not match subjects")

    return LosoSplit(dataset=dataset, split_type=split_type, subjects=subjects, folds=folds, path=source)


def select_loso_folds(
    split: LosoSplit,
    *,
    fold: int | str | None = None,
    max_folds: int | None = None,
) -> list[LosoFold]:
    """Select folds without creating new data splits."""

    folds = list(split.folds)
    if fold is not None:
        if isinstance(fold, int):
            try:
                folds = [folds[fold]]
            except IndexError as exc:
                raise ValueError(f"fold index out of range: {fold}") from exc
        else:
            matches = [item for item in folds if item.fold_id == fold or item.test_subject == fold]
            if not matches:
                raise ValueError(f"unknown fold id or subject: {fold}")
            folds = [matches[0]]
    if max_folds is not None:
        if max_folds <= 0:
            raise ValueError("max_folds must be positive")
        folds = folds[:max_folds]
    return folds


def resolve_record_path(record_path: str | Path, *, project_root: Path, raw_root: Path | None = None) -> Path:
    """Resolve a split record path, optionally substituting a server raw root."""

    normalized_parts = tuple(
        part for part in str(record_path).replace("\\", "/").split("/") if part
    )
    if raw_root is not None:
        lowered = tuple(part.lower() for part in normalized_parts)
        for index in range(len(normalized_parts) - 1):
            if lowered[index : index + 2] == ("data", "raw"):
                return raw_root.joinpath(*normalized_parts[index + 2 :]).resolve()

    path = Path(record_path)
    if path.is_absolute():
        return path

    parts = path.parts
    if raw_root is not None and len(parts) >= 2 and parts[0] == "data" and parts[1] == "raw":
        return raw_root.joinpath(*parts[2:]).resolve()
    return project_root.joinpath(path).resolve()
