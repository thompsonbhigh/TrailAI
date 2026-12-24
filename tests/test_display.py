from pathlib import Path

import pytest
from test_statistics import create_statistics

from trailai.display import (
    display_image,
    display_performance,
    display_summary,
    format_confidence,
)
from trailai.models import (
    Detection,
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    PerformanceMetrics,
    Statistics,
    Taxonomy,
)


@pytest.mark.parametrize(
    "num, expected",
    [
        (0.9534, "95.34%"),
        (0.0, "0.00%"),
        (None, "N/A"),
        (0.7812, "78.12%"),
        (1.0, "100.00%"),
    ],
)
def test_format_confidence(num: float | None, expected: str) -> None:
    assert format_confidence(num) == expected


@pytest.mark.parametrize(
    "image",
    [
        (
            ImagePrediction(
                filepath=Path("/example/image.jpg"),
                status=ImageStatus.FULLY_CLASSIFIED,
                detections=[
                    Detection(
                        status=DetectionStatus.CLASSIFIED,
                        taxonomy=Taxonomy(
                            taxonomic_class="mammalia",
                            order="rodentia",
                            family="sciuridae",
                            genus="tamias",
                            species="striatus",
                            common_name="eastern chipmunk",
                        ),
                        detection_confidence=0.7823,
                        classification_confidence=0.9782,
                    )
                ],
            )
        ),
        (
            ImagePrediction(
                filepath=Path("/example/image.jpg"),
                status=ImageStatus.FULLY_CLASSIFIED,
                detections=[
                    Detection(
                        status=DetectionStatus.CLASSIFIED,
                        taxonomy=Taxonomy(
                            taxonomic_class="mammalia",
                            order="rodentia",
                            family="sciuridae",
                            genus="tamias",
                            species="striatus",
                            common_name="eastern chipmunk",
                        ),
                    )
                ],
            )
        ),
        (
            ImagePrediction(
                filepath=Path("/example/image.jpg"),
                status=ImageStatus.FULLY_CLASSIFIED,
                detections=[
                    Detection(
                        status=DetectionStatus.CLASSIFIED,
                        taxonomy=Taxonomy(
                            taxonomic_class="mammalia",
                            order="rodentia",
                            family="sciuridae",
                            genus="tamias",
                            species="striatus",
                            common_name="eastern chipmunk",
                        ),
                        detection_confidence=0.7823,
                        classification_confidence=0.9782,
                    ),
                    Detection(
                        status=DetectionStatus.CLASSIFIED,
                        taxonomy=Taxonomy(
                            taxonomic_class="mammalia",
                            order="bearia",
                            family="sciuridae",
                            genus="tamias",
                            species="striatus",
                            common_name="black bear",
                        ),
                        detection_confidence=0.7823,
                        classification_confidence=0.9782,
                    ),
                ],
            )
        ),
    ],
)
def test_display_image(
    image: ImagePrediction,
    capsys: pytest.CaptureFixture[str],
) -> None:
    display_image(image)

    captured = capsys.readouterr()

    for detection in image.detections:
        assert detection.taxonomy is not None
        assert detection.taxonomy.common_name.title() in captured.out
        assert detection.taxonomy.order.title() in captured.out
        assert format_confidence(detection.detection_confidence) in captured.out
        assert format_confidence(detection.classification_confidence) in captured.out


def test_display_failed_image(capsys: pytest.CaptureFixture[str]) -> None:
    failed_image: ImagePrediction = ImagePrediction(
        filepath=Path("/failed/image.jpg"), failures=["DETECTOR", "CLASSIFIER"]
    )

    display_image(failed_image)

    captured = capsys.readouterr()

    assert "Failures:" in captured.out

    for failure in failed_image.failures:
        assert failure in captured.out


def test_display_blank_image(capsys: pytest.CaptureFixture[str]) -> None:
    blank_image: ImagePrediction = ImagePrediction(
        filepath=Path("/blank/image.jpg"),
        status=ImageStatus.BLANK,
        detections=[
            Detection(
                status=DetectionStatus.BLANK,
                taxonomy=Taxonomy(
                    taxonomic_class="",
                    order="",
                    family="",
                    genus="",
                    species="",
                    common_name="blank",
                ),
                detection_confidence=0.7823,
                classification_confidence=0.9782,
            )
        ],
    )

    display_image(blank_image)

    captured = capsys.readouterr()

    assert "Status: Blank" in captured.out


def test_display_unclassified_image(
    capsys: pytest.CaptureFixture[str],
) -> None:
    unclassified_image: ImagePrediction = ImagePrediction(
        filepath=Path("/unclassified/image.jpg"),
        status=ImageStatus.UNCLASSIFIED,
        detections=[
            Detection(
                status=DetectionStatus.UNCLASSIFIED,
            )
        ],
    )

    display_image(unclassified_image)

    captured = capsys.readouterr()

    assert "Status: Unclassified" in captured.out


def test_display_empty_order_image(capsys: pytest.CaptureFixture[str]) -> None:
    empty_order_image: ImagePrediction = ImagePrediction(
        filepath=Path("/example/image.jpg"),
        status=ImageStatus.FULLY_CLASSIFIED,
        detections=[
            Detection(
                status=DetectionStatus.CLASSIFIED,
                taxonomy=Taxonomy(
                    taxonomic_class="mammalia",
                    order="",
                    family="sciuridae",
                    genus="tamias",
                    species="striatus",
                    common_name="eastern chipmunk",
                ),
            )
        ],
    )

    display_image(empty_order_image)

    captured = capsys.readouterr()

    assert "Order: Unknown" in captured.out


def test_display_no_taxonomy_image(capsys: pytest.CaptureFixture[str]) -> None:
    no_taxonomy_image: ImagePrediction = ImagePrediction(
        filepath=Path("/example/image.jpg"),
        status=ImageStatus.FULLY_CLASSIFIED,
        detections=[Detection(status=DetectionStatus.CLASSIFIED)],
    )

    display_image(no_taxonomy_image)

    captured = capsys.readouterr()

    assert "Species: " not in captured.out


def test_display_summary(capsys: pytest.CaptureFixture[str]) -> None:
    stats: Statistics = create_statistics(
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
    )

    display_summary(stats)

    captured = capsys.readouterr()

    assert "Total: 6" in captured.out
    assert "Fully Classified: 1" in captured.out
    assert "Partially Classified: 1" in captured.out
    assert "Unclassified: 1" in captured.out
    assert "Blank: 1" in captured.out
    assert "No Detections: 1" in captured.out
    assert "Failed: 1" in captured.out

    assert "Classified: 3" in captured.out
    assert "Unclassified: 2" in captured.out


def test_performance_display_with_inference(capsys: pytest.CaptureFixture[str]) -> None:
    metrics: PerformanceMetrics = PerformanceMetrics(
        inference_time=5.0, processing_time=10.0, total_time=15.0, image_count=15
    )

    display_performance(metrics)

    captured = capsys.readouterr()

    assert "Inference Time: 5.000" in captured.out
    assert "Processing Time: 10.000" in captured.out
    assert "Total Time: 15.000" in captured.out
    assert "Image Count: 15" in captured.out
    assert "Images per Second: 1.000" in captured.out


def test_performance_display_without_inference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics: PerformanceMetrics = PerformanceMetrics(
        inference_time=None, processing_time=10.0, total_time=15.0, image_count=15
    )

    display_performance(metrics)

    captured = capsys.readouterr()

    assert "Inference Time: No inference" in captured.out
    assert "Processing Time: 10.000" in captured.out
    assert "Total Time: 15.000" in captured.out
    assert "Image Count: 15" in captured.out
    assert "Images per Second: 1.000" in captured.out
