"""Function definitions for calculating statistics."""

from trailai.models import (
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    Statistics,
)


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
