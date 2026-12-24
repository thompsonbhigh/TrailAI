"""Process and display SpeciesNet wildlife predictions."""

import subprocess
import sys
import time
from pathlib import Path

from trailai.cli import parse_arguments
from trailai.display import display_image, display_performance, display_summary
from trailai.inference import build_speciesnet_command, run_speciesnet
from trailai.models import PerformanceMetrics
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

    total_time_start = time.perf_counter()
    inference_time: float | None = None

    args = parse_arguments()

    if args.input:
        try:
            validate_input_directory(args.input)
            prepare_output_directory(args.output)
        except OSError as error:
            print(error, file=sys.stderr)
            return 1

        predictions_file: Path = args.output / "predictions.json"

        speciesnet_command = build_speciesnet_command(
            args.input, predictions_file, args.country, args.state
        )

        try:
            inference_time_start = time.perf_counter()
            run_speciesnet(speciesnet_command)
            inference_time_end = time.perf_counter()
            inference_time = inference_time_end - inference_time_start
        except subprocess.CalledProcessError as error:
            print(
                f"Error: SpeciesNet execution failed with exit code {error.returncode}",
                file=sys.stderr,
            )

            return error.returncode
    else:
        predictions_file = args.predictions

    try:
        validate_predictions_file(predictions_file)
    except (FileNotFoundError, IsADirectoryError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    processing_time_start = time.perf_counter()
    prediction_data = load_predictions(predictions_file)
    images = []

    for prediction in prediction_data:
        images.append(process_image(prediction))

    statistics = calculate_statistics(images)
    processing_time_end = time.perf_counter()

    print("{:=^50}".format(""))
    print("{:^50}".format("TRAIL AI"))
    print("{:=^50}".format(""))
    print()

    for image in images:
        display_image(image)

    display_summary(statistics)
    total_time_end = time.perf_counter()

    time_metrics: PerformanceMetrics = PerformanceMetrics(
        inference_time=inference_time,
        processing_time=processing_time_end - processing_time_start,
        total_time=total_time_end - total_time_start,
        image_count=len(images),
    )

    display_performance(time_metrics)

    return 0


if __name__ == "__main__":
    sys.exit(main())
