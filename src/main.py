"""Process and display SpeciesNet wildlife predictions."""

import sys
from pathlib import Path

from trailai.display import display_image, display_summary
from trailai.processing import process_image
from trailai.reader import load_predictions
from trailai.statistics import calculate_statistics

PREDICTIONS_PATH = Path("./output/predictions.json")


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
