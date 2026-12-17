from pathlib import Path

import pytest

from trailai.models import (
    Detection,
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    Taxonomy,
)
from trailai.processing import (
    determine_image_status,
    extract_taxonomy,
    process_detection,
    process_image,
)
from trailai.reader import RawDetection, RawPrediction


class TestExtractTaxonomy:
    def test_extract_taxonomy(
        self, classified_detection: RawDetection
    ) -> None:
        taxonomy: Taxonomy = extract_taxonomy(
            classified_detection["processed_classification"]["class"]
        )

        assert taxonomy.taxonomic_class == "mammalia"
        assert taxonomy.order == "rodentia"
        assert taxonomy.family == "sciuridae"
        assert taxonomy.genus == "tamias"
        assert taxonomy.species == "striatus"
        assert taxonomy.common_name == "eastern chipmunk"

    def test_extract_empty_taxonomy(
        self, blank_detection: RawDetection
    ) -> None:
        taxonomy: Taxonomy = extract_taxonomy(
            blank_detection["processed_classification"]["class"]
        )

        assert taxonomy.taxonomic_class == ""
        assert taxonomy.order == ""
        assert taxonomy.family == ""
        assert taxonomy.genus == ""
        assert taxonomy.species == ""
        assert taxonomy.common_name == "blank"


class TestProcessDetection:
    def test_classified_detection(
        self, classified_detection: RawDetection
    ) -> None:
        detection: Detection = process_detection(classified_detection)

        assert detection.status == DetectionStatus.CLASSIFIED
        assert detection.taxonomy is not None
        assert detection.taxonomy.taxonomic_class == "mammalia"
        assert detection.taxonomy.order == "rodentia"
        assert detection.taxonomy.family == "sciuridae"
        assert detection.taxonomy.genus == "tamias"
        assert detection.taxonomy.species == "striatus"
        assert detection.taxonomy.common_name == "eastern chipmunk"
        assert detection.detection_confidence == 0.7834
        assert detection.classification_confidence == 0.9674

    def test_blank_detection(self, blank_detection: RawDetection) -> None:
        detection: Detection = process_detection(blank_detection)

        assert detection.status == DetectionStatus.BLANK
        assert detection.taxonomy is not None
        assert detection.taxonomy.taxonomic_class == ""
        assert detection.taxonomy.order == ""
        assert detection.taxonomy.family == ""
        assert detection.taxonomy.genus == ""
        assert detection.taxonomy.species == ""
        assert detection.taxonomy.common_name == "blank"
        assert detection.detection_confidence == 0.1088
        assert detection.classification_confidence == 0.958

    def test_unclassified_detection(
        self, unclassified_detection: RawDetection
    ) -> None:
        detection: Detection = process_detection(unclassified_detection)

        assert detection.status == DetectionStatus.UNCLASSIFIED
        assert detection.taxonomy is None
        assert detection.detection_confidence == 0.9156
        assert detection.classification_confidence is None

    def test_no_cv_detection(self, no_cv_detection: RawDetection) -> None:
        detection: Detection = process_detection(no_cv_detection)

        assert detection.status == DetectionStatus.UNCLASSIFIED
        assert detection.taxonomy is not None
        assert detection.taxonomy.common_name == "no cv result"
        assert detection.detection_confidence == 0.4346
        assert detection.classification_confidence == 0.9251


class TestDetermineImageStatus:
    @pytest.mark.parametrize(
        "detections, failures, expected_status",
        [
            ([], [], ImageStatus.NO_DETECTIONS),
            (["classified_detection"], [], ImageStatus.FULLY_CLASSIFIED),
            (["unclassified_detection"], [], ImageStatus.UNCLASSIFIED),
            (["blank_detection"], [], ImageStatus.BLANK),
            (
                ["classified_detection", "classified_detection"],
                [],
                ImageStatus.FULLY_CLASSIFIED,
            ),
            (
                ["classified_detection", "blank_detection"],
                [],
                ImageStatus.PARTIALLY_CLASSIFIED,
            ),
            (
                ["classified_detection", "unclassified_detection"],
                [],
                ImageStatus.PARTIALLY_CLASSIFIED,
            ),
            (
                ["blank_detection", "unclassified_detection"],
                [],
                ImageStatus.UNCLASSIFIED,
            ),
            (["blank_detection", "blank_detection"], [], ImageStatus.BLANK),
            ([], ["Detector failure"], ImageStatus.FAILED),
            ([], ["Classifier failure"], ImageStatus.FAILED),
        ],
    )
    def test_determine_image_status(
        self,
        request: pytest.FixtureRequest,
        detections: list[str],
        failures: list[str],
        expected_status: ImageStatus,
    ) -> None:
        detection_list: list[Detection] = []

        for fixture in detections:
            detection: RawDetection = request.getfixturevalue(fixture)
            detection_list.append(process_detection(detection=detection))

        image_status = determine_image_status(detection_list, failures)

        assert image_status == expected_status


class TestProcessImage:
    def test_process_image(self, prediction: RawPrediction) -> None:
        processed_image: ImagePrediction = process_image(prediction)

        assert processed_image.filepath == Path("input/1159.jpg")
        assert processed_image.filename == "1159.jpg"
        assert processed_image.detections[0].taxonomy is not None
        assert processed_image.detections[2].taxonomy is not None
        assert (
            processed_image.detections[0].taxonomy.common_name
            == "eastern chipmunk"
        )
        assert processed_image.detections[2].taxonomy.common_name == "animal"
        assert (
            processed_image.detections[1].status
            == DetectionStatus.UNCLASSIFIED
        )
        assert processed_image.status == ImageStatus.PARTIALLY_CLASSIFIED

    def test_failed_image(self, failed_image: RawPrediction) -> None:
        processed_image: ImagePrediction = process_image(failed_image)

        assert processed_image.status == ImageStatus.FAILED
