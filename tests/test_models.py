from pathlib import Path

from trailai.models import (
    Detection,
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    PerformanceMetrics,
    Taxonomy,
)


class TestDetection:
    def test_default_values(self) -> None:
        detection = Detection()

        assert detection.status == DetectionStatus.UNCLASSIFIED
        assert detection.taxonomy is None
        assert detection.detection_confidence is None
        assert detection.classification_confidence is None

    def test_custom_values(self) -> None:
        detection = Detection(
            status=DetectionStatus.CLASSIFIED,
            taxonomy=Taxonomy(
                taxonomic_class="class",
                order="order",
                family="family",
                genus="genus",
                species="species",
                common_name="common_name",
            ),
            detection_confidence=0.7621,
            classification_confidence=0.9821,
        )

        assert detection.status == DetectionStatus.CLASSIFIED
        assert detection.taxonomy is not None
        assert detection.taxonomy.taxonomic_class == "class"
        assert detection.taxonomy.order == "order"
        assert detection.taxonomy.family == "family"
        assert detection.taxonomy.genus == "genus"
        assert detection.taxonomy.species == "species"
        assert detection.taxonomy.common_name == "common_name"
        assert detection.detection_confidence == 0.7621
        assert detection.classification_confidence == 0.9821


class TestImage:
    def test_default_values(self) -> None:
        filepath = Path("/test/file/path.jpg")

        image = ImagePrediction(filepath=filepath)

        assert image.status == ImageStatus.UNCLASSIFIED
        assert image.detections == []
        assert image.failures == []

    def test_filename(self) -> None:
        filepath = Path("/test/file/name.jpg")

        image = ImagePrediction(filepath=filepath)

        assert image.filename == "name.jpg"

        image.filepath = Path("/test/file/new.jpg")

        assert image.filename == "new.jpg"

    def test_independent_detection_lists(self) -> None:
        image1 = ImagePrediction(filepath=Path("/test/img1.jpg"))
        image2 = ImagePrediction(filepath=Path("/test/img2.jpg"))

        image1.detections.append(Detection(status=DetectionStatus.CLASSIFIED))

        assert image1.detections[0].status == DetectionStatus.CLASSIFIED
        assert image2.detections == []

    def test_independent_failure_lists(self) -> None:
        image1 = ImagePrediction(filepath=Path("/test/img1.jpg"))
        image2 = ImagePrediction(filepath=Path("/test/img2.jpg"))

        image1.failures.append("FAILURE")

        assert image1.failures[0] == "FAILURE"
        assert image2.failures == []


class TestPerformanceMetrics:
    def test_zero_execution_time(self) -> None:
        metrics: PerformanceMetrics = PerformanceMetrics(
            inference_time=0.0, processing_time=0.0, total_time=0.0, image_count=100
        )

        assert metrics.images_per_second == 0.0

    def test_zero_images(self) -> None:
        metrics: PerformanceMetrics = PerformanceMetrics(
            inference_time=10.0, processing_time=10.0, total_time=20.0, image_count=0
        )

        assert metrics.images_per_second == 0.0

    def test_images_per_second_calculation(self) -> None:
        metrics: PerformanceMetrics = PerformanceMetrics(
            inference_time=None, processing_time=10.0, total_time=10.0, image_count=20
        )

        assert metrics.images_per_second == 2
