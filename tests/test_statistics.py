from pathlib import Path

import pytest

from trailai.models import (
    Detection,
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    Statistics,
)
from trailai.statistics import calculate_statistics


def create_statistics(
    total_images: int = 0,
    fully_classified_images: int = 0,
    partially_classified_images: int = 0,
    unclassified_images: int = 0,
    blank_images: int = 0,
    no_detections_images: int = 0,
    failed_images: int = 0,
    total_detections: int = 0,
    classified_detections: int = 0,
    unclassified_detections: int = 0,
    blank_detections: int = 0,
) -> Statistics:
    stats: Statistics = {
        "images": {
            "total": total_images,
            ImageStatus.FULLY_CLASSIFIED: fully_classified_images,
            ImageStatus.PARTIALLY_CLASSIFIED: partially_classified_images,
            ImageStatus.UNCLASSIFIED: unclassified_images,
            ImageStatus.BLANK: blank_images,
            ImageStatus.NO_DETECTIONS: no_detections_images,
            ImageStatus.FAILED: failed_images,
        },
        "detections": {
            "total": total_detections,
            DetectionStatus.CLASSIFIED: classified_detections,
            DetectionStatus.UNCLASSIFIED: unclassified_detections,
            DetectionStatus.BLANK: blank_detections,
        },
    }

    return stats


@pytest.mark.parametrize(
    "image_list, expected_stats",
    [
        ([], create_statistics()),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.FULLY_CLASSIFIED,
                    detections=[
                        Detection(status=DetectionStatus.CLASSIFIED),
                        Detection(status=DetectionStatus.CLASSIFIED),
                    ],
                )
            ],
            create_statistics(
                total_images=1,
                fully_classified_images=1,
                total_detections=2,
                classified_detections=2,
            ),
        ),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.BLANK,
                    detections=[Detection(status=DetectionStatus.BLANK)],
                )
            ],
            create_statistics(
                total_images=1,
                blank_images=1,
                total_detections=1,
                blank_detections=1,
            ),
        ),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.FAILED,
                    failures=["DETECTOR"],
                )
            ],
            create_statistics(total_images=1, failed_images=1),
        ),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.NO_DETECTIONS,
                )
            ],
            create_statistics(total_images=1, no_detections_images=1),
        ),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.PARTIALLY_CLASSIFIED,
                    detections=[
                        Detection(status=DetectionStatus.CLASSIFIED),
                        Detection(status=DetectionStatus.UNCLASSIFIED),
                    ],
                )
            ],
            create_statistics(
                total_images=1,
                partially_classified_images=1,
                total_detections=2,
                classified_detections=1,
                unclassified_detections=1,
            ),
        ),
        (
            [
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.FULLY_CLASSIFIED,
                    detections=[
                        Detection(status=DetectionStatus.CLASSIFIED),
                        Detection(status=DetectionStatus.CLASSIFIED),
                    ],
                ),
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.PARTIALLY_CLASSIFIED,
                    detections=[
                        Detection(status=DetectionStatus.CLASSIFIED),
                        Detection(status=DetectionStatus.UNCLASSIFIED),
                    ],
                ),
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.UNCLASSIFIED,
                    detections=[
                        Detection(status=DetectionStatus.UNCLASSIFIED)
                    ],
                ),
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.BLANK,
                    detections=[Detection(status=DetectionStatus.BLANK)],
                ),
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.NO_DETECTIONS,
                ),
                ImagePrediction(
                    filepath=Path("path/image.jpg"),
                    status=ImageStatus.FAILED,
                    failures=["DETECTOR"],
                ),
            ],
            create_statistics(
                total_images=6,
                fully_classified_images=1,
                partially_classified_images=1,
                unclassified_images=1,
                blank_images=1,
                no_detections_images=1,
                failed_images=1,
                total_detections=6,
                classified_detections=3,
                unclassified_detections=2,
                blank_detections=1,
            ),
        ),
    ],
)
def test_calculate_statistics(
    image_list: list[ImagePrediction], expected_stats: Statistics
) -> None:
    stats: Statistics = calculate_statistics(image_list)

    assert stats == expected_stats
