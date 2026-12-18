from pathlib import Path

import pytest

from trailai.cli import parse_arguments


def test_input_arg() -> None:
    args = parse_arguments(["-i", "./input"])

    assert args.predictions is None
    assert args.input == Path("input")
    assert args.output == Path("output")
    assert args.country is None
    assert args.state is None


def test_predictions_arg() -> None:
    args = parse_arguments(["-p", "./output/predictions.json"])

    assert args.input is None
    assert args.predictions == Path("output/predictions.json")


def test_custom_output_arg() -> None:
    args = parse_arguments(["-i", "./input", "-o", "./results"])

    assert args.output == Path("results")


def test_region_args() -> None:
    args = parse_arguments(["-i", "./input", "-c", "USA", "-s", "TX"])

    assert args.country == "USA"
    assert args.state == "TX"


def test_long_args() -> None:
    args = parse_arguments(
        [
            "--input",
            "./input",
            "--output",
            "./results",
            "--country",
            "USA",
            "--state",
            "TX",
        ]
    )

    assert args.input == Path("input")
    assert args.output == Path("results")
    assert args.country == "USA"
    assert args.state == "TX"


def test_invalid_length_country() -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["-i", "./input", "-c", "US"])

    assert exc_info.value.code == 2


def test_invalid_length_state() -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["-i", "./input", "-s", "TEXAS"])

    assert exc_info.value.code == 2


def test_missing_required_args() -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_arguments([])

    assert exc_info.value.code == 2


def test_mutually_exclusive_args() -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["-i", "./input", "-p", "predictions.json"])

    assert exc_info.value.code == 2


def test_help_arg(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["--help"])

    captured = capsys.readouterr()

    assert exc_info.value.code == 0
    assert "--help" in captured.out
    assert "--input" in captured.out
    assert "--output" in captured.out
    assert "--predictions" in captured.out
    assert "--country" in captured.out
    assert "--state" in captured.out
