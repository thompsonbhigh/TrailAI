"""Enum and dataclass definitions."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, TypedDict


class DetectionStatus(StrEnum):
    CLASSIFIED = "classified"
    UNCLASSIFIED = "unclassified"
    BLANK = "blank"


class ImageStatus(StrEnum):
    FULLY_CLASSIFIED = "fully_classified"
    PARTIALLY_CLASSIFIED = "partially_classified"
    UNCLASSIFIED = "unclassified"
    BLANK = "blank"
    NO_DETECTIONS = "no_detections"
    FAILED = "failed"


@dataclass
class Taxonomy:
    taxonomic_class: str
    order: str
    family: str
    genus: str
    species: str
    common_name: str


@dataclass
class Detection:
    status: DetectionStatus = DetectionStatus.UNCLASSIFIED
    taxonomy: Taxonomy | None = None
    detection_confidence: float | None = None
    classification_confidence: float | None = None


@dataclass
class ImagePrediction:
    filepath: Path
    status: ImageStatus = ImageStatus.UNCLASSIFIED
    detections: list[Detection] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def filename(self) -> str:
        return self.filepath.name


Statistics = TypedDict(
    "Statistics",
    {
        "images": dict[ImageStatus | Literal["total"], int],
        "detections": dict[DetectionStatus | Literal["total"], int],
    },
)
