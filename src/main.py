"""Process and display SpeciesNet wildlife predictions."""

import json
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, NotRequired, TypedDict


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

PREDICTIONS_PATH = Path("./output/predictions.json")


def format_confidence(confidence: float | None) -> str:
    """Formats confidence float into a percentage or N/A."""

    if confidence is None:
        return "N/A"

    return f"{confidence:.2%}"


def load_predictions(filepath: Path) -> list[RawPrediction]:
    """Load prediction data from a given json file."""

    path = Path(filepath)
    with open(path, "r") as f:
        data: SpeciesNetOutput = json.load(f)
    return data["predictions"]


def extract_taxonomy(classification: str) -> Taxonomy:
    """Extract taxonomic information from a classification string."""

    classification_list = classification.split(";")
    taxonomy = Taxonomy(
        taxonomic_class=classification_list[1],
        order=classification_list[2],
        family=classification_list[3],
        genus=classification_list[4],
        species=classification_list[5],
        common_name=classification_list[6],
    )
    return taxonomy


def process_detection(detection: RawDetection) -> Detection:
    """Format detection information from a given detection dictionary."""

    processed_detection = Detection()

    processed_detection.detection_confidence = detection.get("conf")
    classification = detection.get("processed_classification")

    if not classification:
        processed_detection.status = DetectionStatus.UNCLASSIFIED
        return processed_detection

    processed_detection.taxonomy = extract_taxonomy(
        classification.get("class")
    )
    processed_detection.classification_confidence = classification.get("score")
    processed_detection.status = DetectionStatus.CLASSIFIED

    if processed_detection.taxonomy.common_name == "blank":
        processed_detection.status = DetectionStatus.BLANK

    elif processed_detection.taxonomy.common_name == "no cv result":
        processed_detection.status = DetectionStatus.UNCLASSIFIED

    return processed_detection


def determine_image_status(
    detections: list[Detection], failures: list[str]
) -> ImageStatus:
    """Determine status of an image given its detections and failures."""

    if failures:
        return ImageStatus.FAILED

    if not detections:
        return ImageStatus.NO_DETECTIONS

    classified = 0
    blank = 0

    for detection in detections:
        if detection.status == DetectionStatus.CLASSIFIED:
            classified += 1
        elif detection.status == DetectionStatus.BLANK:
            blank += 1

    if classified == len(detections):
        return ImageStatus.FULLY_CLASSIFIED
    elif blank == len(detections):
        return ImageStatus.BLANK
    elif classified > 0:
        return ImageStatus.PARTIALLY_CLASSIFIED
    else:
        return ImageStatus.UNCLASSIFIED


def process_image(prediction: RawPrediction) -> ImagePrediction:
    """Format an image from prediction information."""

    processed_image = ImagePrediction(filepath=Path(prediction["filepath"]))

    processed_image.failures = prediction.get("failures", [])

    if processed_image.failures:
        processed_image.status = ImageStatus.FAILED
        return processed_image

    for detection in prediction.get("detections", []):
        processed_image.detections.append(process_detection(detection))

    processed_image.status = determine_image_status(
        processed_image.detections, processed_image.failures
    )

    return processed_image


def calculate_statistics(images: list[ImagePrediction]) -> Statistics:
    """Calculate statistics of all images from list of images."""

    stats: Statistics = {
        "images": {
            "total": 0,
            ImageStatus.FULLY_CLASSIFIED: 0,
            ImageStatus.PARTIALLY_CLASSIFIED: 0,
            ImageStatus.UNCLASSIFIED: 0,
            ImageStatus.BLANK: 0,
            ImageStatus.NO_DETECTIONS: 0,
            ImageStatus.FAILED: 0,
        },
        "detections": {
            "total": 0,
            DetectionStatus.CLASSIFIED: 0,
            DetectionStatus.UNCLASSIFIED: 0,
            DetectionStatus.BLANK: 0,
        },
    }

    for image in images:
        stats["images"]["total"] += 1
        stats["images"][image.status] += 1

        for detection in image.detections:
            stats["detections"]["total"] += 1
            stats["detections"][detection.status] += 1

    assert (
        stats["images"]["total"]
        == stats["images"][ImageStatus.FULLY_CLASSIFIED]
        + stats["images"][ImageStatus.PARTIALLY_CLASSIFIED]
        + stats["images"][ImageStatus.UNCLASSIFIED]
        + stats["images"][ImageStatus.BLANK]
        + stats["images"][ImageStatus.NO_DETECTIONS]
        + stats["images"][ImageStatus.FAILED]
    ), "total_images != total of image types"
    assert (
        stats["detections"]["total"]
        == stats["detections"][DetectionStatus.CLASSIFIED]
        + stats["detections"][DetectionStatus.UNCLASSIFIED]
        + stats["detections"][DetectionStatus.BLANK]
    ), "total_detections != total of detection types"

    return stats


def display_image(image: ImagePrediction) -> None:
    """Display image information in a readable format."""

    print("Image:", image.filename)

    status = image.status.replace("_", " ")
    print("\tStatus:", status.capitalize())

    if image.failures:
        print("\tFailures:")
        for failure in image.failures:
            print("\t\t", failure)

    for detection in image.detections:
        if detection.status != DetectionStatus.CLASSIFIED:
            continue

        if detection.taxonomy is None:
            continue

        print("\tSpecies:", detection.taxonomy.common_name.title())
        print("\tOrder:", detection.taxonomy.order.title() or "Unknown")
        print(
            "\tDetection Confidence:",
            format_confidence(detection.detection_confidence),
        )
        print(
            "\tClassification Confidence:",
            format_confidence(detection.classification_confidence),
        )
        print()


def display_summary(statistics: Statistics) -> None:
    """Display statistics of the images in a readable format."""

    print()
    print("{:=^50}".format(""))
    print("{:^50}".format("SUMMARY"))
    print("{:=^50}".format(""))
    print()
    print("\tIMAGES")
    print("\t\tTotal:", statistics["images"]["total"])
    print(
        "\t\tFully Classified:",
        statistics["images"][ImageStatus.FULLY_CLASSIFIED],
    )
    print(
        "\t\tPartially Classified:",
        statistics["images"][ImageStatus.PARTIALLY_CLASSIFIED],
    )
    print("\t\tUnclassified:", statistics["images"][ImageStatus.UNCLASSIFIED])
    print("\t\tBlank:", statistics["images"][ImageStatus.BLANK])
    print(
        "\t\tNo Detections:", statistics["images"][ImageStatus.NO_DETECTIONS]
    )
    print("\t\tFailed:", statistics["images"][ImageStatus.FAILED])
    print()
    print("\tDETECTIONS")
    print("\t\tTotal:", statistics["detections"]["total"])
    print(
        "\t\tClassified:", statistics["detections"][DetectionStatus.CLASSIFIED]
    )
    print(
        "\t\tUnclassified:",
        statistics["detections"][DetectionStatus.UNCLASSIFIED],
    )
    print("\t\tBlank:", statistics["detections"][DetectionStatus.BLANK])
    print()
    print("{:=^50}".format(""))


def main() -> int:
    """Run the TrailAI prediction processing pipeline."""

    prediction_data = load_predictions(PREDICTIONS_PATH)
    images = []

    for prediction in prediction_data:
        images.append(process_image(prediction))

    statistics = calculate_statistics(images)

    print("{:=^50}".format(""))
    print("{:^50}".format("TRAIL AI"))
    print("{:=^50}".format(""))
    print()

    for image in images:
        display_image(image)

    display_summary(statistics)

    return 0


if __name__ == "__main__":
    sys.exit(main())
