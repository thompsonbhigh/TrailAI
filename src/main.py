"""Process and display SpeciesNet wildlife predictions."""

import json
import sys
from pathlib import Path

PREDICTIONS_PATH = Path("./output/predictions.json")


def load_predictions(filepath):
    path = Path(filepath)
    with open(path, "r") as f:
        data = json.load(f)
    return data["predictions"]


def extract_taxonomy(classification):
    if not classification:
        return None

    classification_list = classification.split(";")
    taxonomy = {}
    taxonomy["common_name"] = classification_list[6]
    taxonomy["class"] = classification_list[1]
    taxonomy["order"] = classification_list[2]
    taxonomy["family"] = classification_list[3]
    taxonomy["genus"] = classification_list[4]
    taxonomy["species"] = classification_list[5]
    return taxonomy


def process_detection(detection):
    processed_detection = {}
    processed_detection["detection_confidence"] = detection.get("conf")
    classification = detection.get("processed_classification")

    if not classification:
        processed_detection["status"] = "unclassified"
        processed_detection["taxonomy"] = None
        processed_detection["classification_confidence"] = None
        return processed_detection

    processed_detection["taxonomy"] = extract_taxonomy(classification.get("class"))
    processed_detection["classification_confidence"] = classification.get("score")

    if processed_detection["taxonomy"].get("common_name") == "blank":
        processed_detection["status"] = "blank"
        return processed_detection

    if processed_detection["taxonomy"].get("common_name") == "no cv result":
        processed_detection["status"] = "unclassified"
        return processed_detection

    processed_detection["status"] = "classified"
    return processed_detection


def determine_image_status(detections, failures):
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


def process_image(prediction):
    image = {}
    image["detections"] = []
    image["filepath"] = prediction["filepath"]
    image["filename"] = Path(image["filepath"]).name

    image["failures"] = prediction.get("failures", [])

    if image["failures"]:
        image["status"] = "failed"
        return image

    for detection in prediction.get("detections", []):
        image["detections"].append(process_detection(detection))

    image["status"] = determine_image_status(image["detections"], image["failures"])

    return image


def calculate_statistics(images):
    stats = {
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


def display_image(image):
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

        taxonomy = detection.get("taxonomy")

        print("\tSpecies:", taxonomy.get("common_name").title())
        print("\tOrder:", taxonomy.get("order").title() or "Unknown")
        print(
            "\tDetection Confidence: {:.2%}".format(
                detection.get("detection_confidence")
            )
        )
        print(
            "\tClassification Confidence: {:.2%}".format(
                detection.get("classification_confidence")
            )
        )
        print()


def display_summary(statistics):
    print()
    print("{:=^50}".format(""))
    print("{:^50}".format("SUMMARY"))
    print("{:=^50}".format(""))
    print()
    print("\tIMAGES")
    print("\t\tTotal:", statistics["images"]["total"])
    print("\t\tFully Classified:", statistics["images"]["fully_classified"])
    print("\t\tPartially Classified:", statistics["images"]["partially_classified"])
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


def main():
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


if __name__ == "__main__":
    sys.exit(main())
