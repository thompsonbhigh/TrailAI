"""Process and display SpeciesNet wildlife predictions."""

import json
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

type Taxonomy = dict[str, str]

Detection = TypedDict(
    "Detection",
    {
        "status": str,
        "taxonomy": Taxonomy | None,
        "detection_confidence": float | None,
        "classification_confidence": float | None,
    },
)

ImagePrediction = TypedDict(
    "ImagePrediction",
    {
        "filepath": str,
        "filename": str,
        "status": str,
        "detections": list[Detection],
        "failures": list[str],
    },
)

Statistics = TypedDict(
    "Statistics", {"images": dict[str, int], "detections": dict[str, int]}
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
    taxonomy = {}
    taxonomy["common_name"] = classification_list[6]
    taxonomy["class"] = classification_list[1]
    taxonomy["order"] = classification_list[2]
    taxonomy["family"] = classification_list[3]
    taxonomy["genus"] = classification_list[4]
    taxonomy["species"] = classification_list[5]
    return taxonomy


def process_detection(detection: RawDetection) -> Detection:
    """Format detection information from a given detection dictionary."""

    detection_confidence = detection.get("conf")
    classification = detection.get("processed_classification")

    if not classification:
        return {
            "status": "unclassified",
            "taxonomy": None,
            "detection_confidence": detection_confidence,
            "classification_confidence": None,
        }

    taxonomy = extract_taxonomy(classification.get("class"))
    classification_confidence = classification.get("score")
    status = "classified"

    if taxonomy.get("common_name") == "blank":
        status = "blank"

    elif taxonomy.get("common_name") == "no cv result":
        status = "unclassified"

    return {
        "status": status,
        "taxonomy": taxonomy,
        "detection_confidence": detection_confidence,
        "classification_confidence": classification_confidence,
    }


def determine_image_status(
    detections: list[Detection], failures: list[str]
) -> str:
    """Determine status of an image given its detections and failures."""

    if failures:
        return "failed"

    if not detections:
        return "no_detections"

    classified = 0
    blank = 0

    for detection in detections:
        if detection["status"] == "classified":
            classified += 1
        elif detection["status"] == "blank":
            blank += 1

    if classified == len(detections):
        return "fully_classified"
    elif blank == len(detections):
        return "blank"
    elif classified > 0:
        return "partially_classified"
    else:
        return "unclassified"


def process_image(prediction: RawPrediction) -> ImagePrediction:
    """Format an image from prediction information."""

    detections: list[Detection] = []
    filepath = prediction["filepath"]
    filename = Path(filepath).name

    failures = prediction.get("failures", [])

    if failures:
        return {
            "filepath": filepath,
            "filename": filename,
            "status": "failed",
            "detections": detections,
            "failures": failures,
        }

    for detection in prediction.get("detections", []):
        detections.append(process_detection(detection))

    status = determine_image_status(detections, failures)

    return {
        "filepath": filepath,
        "filename": filename,
        "status": status,
        "detections": detections,
        "failures": failures,
    }


def calculate_statistics(images: list[ImagePrediction]) -> Statistics:
    """Calculate statistics of all images from list of images."""

    stats: Statistics = {
        "images": {
            "total": 0,
            "fully_classified": 0,
            "partially_classified": 0,
            "unclassified": 0,
            "blank": 0,
            "no_detections": 0,
            "failed": 0,
        },
        "detections": {
            "total": 0,
            "classified": 0,
            "unclassified": 0,
            "blank": 0,
        },
    }

    for image in images:
        stats["images"]["total"] += 1
        stats["images"][image["status"]] += 1

        for detection in image.get("detections"):
            stats["detections"]["total"] += 1
            stats["detections"][detection["status"]] += 1

    assert (
        stats["images"]["total"]
        == stats["images"]["fully_classified"]
        + stats["images"]["partially_classified"]
        + stats["images"]["unclassified"]
        + stats["images"]["blank"]
        + stats["images"]["no_detections"]
        + stats["images"]["failed"]
    ), "total_images != total of image types"
    assert (
        stats["detections"]["total"]
        == stats["detections"]["classified"]
        + stats["detections"]["unclassified"]
        + stats["detections"]["blank"]
    ), "total_detections != total of detection types"

    return stats


def display_image(image: ImagePrediction) -> None:
    """Display image information in a readable format."""

    print("Image:", image.get("filename"))

    status = image["status"].replace("_", " ")
    print("\tStatus:", status.capitalize())

    if image.get("failures"):
        print("\tFailures:")
        for failure in image.get("failures"):
            print("\t\t", failure)

    for detection in image.get("detections", []):
        if detection["status"] != "classified":
            continue

        taxonomy: Taxonomy | None = detection.get("taxonomy")

        if taxonomy is None:
            continue

        print("\tSpecies:", taxonomy["common_name"].title())
        print("\tOrder:", taxonomy["order"].title() or "Unknown")
        print(
            "\tDetection Confidence:",
            format_confidence(detection.get("detection_confidence")),
        )
        print(
            "\tClassification Confidence:",
            format_confidence(detection.get("classification_confidence")),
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
    print("\t\tFully Classified:", statistics["images"]["fully_classified"])
    print(
        "\t\tPartially Classified:",
        statistics["images"]["partially_classified"],
    )
    print("\t\tUnclassified:", statistics["images"]["unclassified"])
    print("\t\tBlank:", statistics["images"]["blank"])
    print("\t\tNo Detections:", statistics["images"]["no_detections"])
    print("\t\tFailed:", statistics["images"]["failed"])
    print()
    print("\tDETECTIONS")
    print("\t\tTotal:", statistics["detections"]["total"])
    print("\t\tClassified:", statistics["detections"]["classified"])
    print("\t\tUnclassified:", statistics["detections"]["unclassified"])
    print("\t\tBlank:", statistics["detections"]["blank"])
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
