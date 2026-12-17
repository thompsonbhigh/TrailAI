"""Processing function definitions."""

from pathlib import Path

from trailai.models import (
    Detection,
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    Taxonomy,
)
from trailai.reader import RawDetection, RawPrediction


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
