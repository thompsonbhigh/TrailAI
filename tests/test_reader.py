import json
from pathlib import Path

import pytest

from trailai.reader import (
    SpeciesNetOutput,
    load_predictions,
)


@pytest.mark.parametrize(
    "example_speciesnet_output, fixture_list",
    [
        (
            SpeciesNetOutput(
                info={"format_version": "20261015"}, predictions=[]
            ),
            ["prediction"],
        ),
        (
            SpeciesNetOutput(
                info={"format_version": "20261015"}, predictions=[]
            ),
            [],
        ),
        (
            SpeciesNetOutput(
                info={"format_version": "20261015"}, predictions=[]
            ),
            ["prediction", "failed_image"],
        ),
    ],
)
def test_load_predictions(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    example_speciesnet_output: SpeciesNetOutput,
    fixture_list: list[str],
) -> None:
    filepath = tmp_path / "example.json"

    prediction_list = []

    for fixture in fixture_list:
        prediction_list.append(request.getfixturevalue(fixture))

    example_speciesnet_output["predictions"] = prediction_list

    example_json = json.dumps(example_speciesnet_output)

    filepath.write_text(example_json)

    predictions = load_predictions(filepath)

    assert predictions == example_speciesnet_output["predictions"]


def test_missing_file(tmp_path: Path) -> None:
    filepath = tmp_path / "missing_file.json"

    with pytest.raises(FileNotFoundError):
        load_predictions(filepath)


def test_invalid_json(tmp_path: Path) -> None:
    filepath = tmp_path / "invalid_json.json"

    filepath.write_text("info: 1, prediction: []")

    with pytest.raises(json.JSONDecodeError):
        load_predictions(filepath)


def test_missing_prediction_keys(
    tmp_path: Path, invalid_prediction: dict[str, object]
) -> None:
    filepath = tmp_path / "missing_keys.json"

    missing_keys_json = json.dumps(invalid_prediction)

    filepath.write_text(missing_keys_json)

    with pytest.raises(KeyError):
        load_predictions(filepath)
