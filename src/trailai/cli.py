import argparse
from collections.abc import Callable
from pathlib import Path


def exact_length(length: int) -> Callable[[str], str]:
    def validate(value: str) -> str:
        if len(value) != length:
            raise argparse.ArgumentTypeError(
                f"must be exactly {length} characters long"
            )

        return value

    return validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="TrailAI", description="Wildlife prediction for trail cam images"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--input", help="Directory containing images", type=Path)
    group.add_argument(
        "-p", "--predictions", help="Existing predictions JSON file", type=Path
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Directory for generated results",
        type=Path,
        default=Path("./output"),
    )
    parser.add_argument(
        "-c",
        "--country",
        help="Three-letter country code",
        type=exact_length(3),
    )
    parser.add_argument(
        "-s", "--state", help="Two-letter US state code", type=exact_length(2)
    )

    return parser


def parse_arguments(
    args: list[str] | None = None,
) -> argparse.Namespace:
    parser = build_parser()
    arguments = parser.parse_args(args)

    return arguments
