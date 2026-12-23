import sys
from pathlib import Path

import pytest

from trailai.inference import build_speciesnet_command


@pytest.mark.parametrize(
    "input_directory, predictions, country, state, expected",
    [
        (
            Path("/input"),
            Path("output/test_predictions.json"),
            None,
            None,
            [
                sys.executable,
                "-m",
                "speciesnet.scripts.run_model",
                "--folders",
                "/input",
                "--predictions_json",
                "output/test_predictions.json",
            ],
        ),
        (
            Path("/input"),
            Path("output/test_predictions.json"),
            "USA",
            None,
            [
                sys.executable,
                "-m",
                "speciesnet.scripts.run_model",
                "--folders",
                "/input",
                "--predictions_json",
                "output/test_predictions.json",
                "--country",
                "USA",
            ],
        ),
        (
            Path("/input"),
            Path("output/test_predictions.json"),
            "USA",
            "TX",
            [
                sys.executable,
                "-m",
                "speciesnet.scripts.run_model",
                "--folders",
                "/input",
                "--predictions_json",
                "output/test_predictions.json",
                "--country",
                "USA",
                "--admin1_region",
                "TX",
            ],
        ),
        (
            Path("/input directory"),
            Path("output/test predictions.json"),
            None,
            None,
            [
                sys.executable,
                "-m",
                "speciesnet.scripts.run_model",
                "--folders",
                "/input directory",
                "--predictions_json",
                "output/test predictions.json",
            ],
        ),
    ],
)
def test_build_speciesnet_command(
    input_directory: Path,
    predictions: Path,
    country: str | None,
    state: str | None,
    expected: list[str],
) -> None:
    result = build_speciesnet_command(input_directory, predictions, country, state)

    assert result == expected


def test_command_without_region() -> None:
    result = build_speciesnet_command(
        Path("/input"), Path("output/test_predictions.json")
    )

    assert result == [
        sys.executable,
        "-m",
        "speciesnet.scripts.run_model",
        "--folders",
        "/input",
        "--predictions_json",
        "output/test_predictions.json",
    ]
