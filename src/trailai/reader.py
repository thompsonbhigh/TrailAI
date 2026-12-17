"""Type definitions of raw SpeciesNet data."""

import json
from pathlib import Path
from typing import NotRequired, TypedDict

RawClassification = TypedDict(
    "RawClassification",
    {
        "class": str,
        "score": float,
        "source": str,
    },
)

RawDetection = TypedDict(
    "RawDetection",
    {
        "category": str,
        "label": str,
        "conf": float,
        "bbox": list[float],
        "raw_classifications": NotRequired[dict[str, list[str | float]]],
        "processed_classification": NotRequired[RawClassification],
    },
)

RawPrediction = TypedDict(
    "RawPrediction",
    {
        "filepath": str,
        "detections": NotRequired[list[RawDetection]],
        "failures": NotRequired[list[str]],
        "model_version": str,
    },
)

SpeciesNetOutput = TypedDict(
    "SpeciesNetOutput",
    {
        "info": dict[str, str],
        "predictions": list[RawPrediction],
    },
)


def load_predictions(filepath: Path) -> list[RawPrediction]:
    """Load prediction data from a given json file."""

    path = Path(filepath)
    with open(path, "r") as f:
        data: SpeciesNetOutput = json.load(f)
    return data["predictions"]
