"""Process and display SpeciesNet wildlife predictions."""

import sys

from trailai.cli import parse_arguments
from trailai.display import display_image, display_summary
from trailai.processing import process_image
from trailai.reader import load_predictions
from trailai.statistics import calculate_statistics
from trailai.validation import (
    prepare_output_directory,
    validate_input_directory,
    validate_predictions_file,
)


def main() -> int:
    """Run the TrailAI prediction processing pipeline."""

    args = parse_arguments()

    if args.input:
        try:
            validate_input_directory(args.input)
        except (NotADirectoryError, FileNotFoundError) as error:
            print(error, file=sys.stderr)
            return 1

        try:
            prepare_output_directory(args.output)
        except NotADirectoryError as error:
            print(error, file=sys.stderr)
            return 1

        print("Input:", args.input)
        print("Output:", args.output)
        print("Country:", args.country)
        print("State:", args.state)

        return 0

    try:
        validate_predictions_file(args.predictions)
    except (FileNotFoundError, IsADirectoryError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    prediction_data = load_predictions(args.predictions)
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
