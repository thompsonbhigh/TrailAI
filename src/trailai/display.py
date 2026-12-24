"""Function definitions for displaying information."""

from trailai.models import (
    DetectionStatus,
    ImagePrediction,
    ImageStatus,
    PerformanceMetrics,
    Statistics,
)


def format_confidence(confidence: float | None) -> str:
    """Formats confidence float into a percentage or N/A."""

    if confidence is None:
        return "N/A"

    return f"{confidence:.2%}"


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
    print("\t\tNo Detections:", statistics["images"][ImageStatus.NO_DETECTIONS])
    print("\t\tFailed:", statistics["images"][ImageStatus.FAILED])
    print()
    print("\tDETECTIONS")
    print("\t\tTotal:", statistics["detections"]["total"])
    print("\t\tClassified:", statistics["detections"][DetectionStatus.CLASSIFIED])
    print(
        "\t\tUnclassified:",
        statistics["detections"][DetectionStatus.UNCLASSIFIED],
    )
    print("\t\tBlank:", statistics["detections"][DetectionStatus.BLANK])


def display_performance(metrics: PerformanceMetrics) -> None:
    print()
    print("{:=^50}".format(""))
    print("{:^50}".format("PERFORMANCE"))
    print("{:=^50}".format(""))
    print()

    if metrics.inference_time is not None:
        print(f"\tInference Time: {metrics.inference_time:.3f}s")
    else:
        print("\tInference Time: No inference")

    print(f"\tProcessing Time: {metrics.processing_time:.3f}s")
    print(f"\tTotal Time: {metrics.total_time:.3f}s")
    print(f"\tImage Count: {metrics.image_count}")
    print(f"\tImages per Second: {metrics.images_per_second:.3f}")
    print()
    print("{:=^50}".format(""))
