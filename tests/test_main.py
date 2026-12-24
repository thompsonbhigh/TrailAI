import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from main import main


def test_main_predictions_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small_full_prediction: dict[str, object],
) -> None:
    file = tmp_path / "temp.json"
    json_info = json.dumps(small_full_prediction)
    file.write_text(json_info)

    monkeypatch.setattr(sys, "argv", ["src/main.py", "-p", str(file)])

    with (
        patch("main.run_speciesnet") as mock_run,
        patch("main.time.perf_counter") as mock_timer,
    ):
        mock_timer.side_effect = [10.0, 12.0, 15.0, 20.0]
        main_returncode = main()
        captured = capsys.readouterr()

    mock_run.assert_not_called()
    assert main_returncode == 0
    assert "TRAIL AI" in captured.out
    assert "SUMMARY" in captured.out
    assert "1600.jpg" in captured.out
    assert captured.err == ""
    assert "PERFORMANCE" in captured.out
    assert "Inference Time: No inference" in captured.out
    assert "Processing Time: 3.000s" in captured.out
    assert "Total Time: 10.000s" in captured.out
    assert "Image Count" in captured.out
    assert "Images per Second" in captured.out


def test_main_input_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small_full_prediction: dict[str, object],
) -> None:
    input_directory = tmp_path / "input"
    input_directory.mkdir()
    output_directory = tmp_path / "output"

    def fake_run_speciesnet(command: list[str]) -> None:
        file = Path(command[command.index("--predictions_json") + 1])
        info = json.dumps(small_full_prediction)
        file.write_text(info)

    monkeypatch.setattr(
        sys,
        "argv",
        ["src/main.py", "-i", str(input_directory), "-o", str(output_directory)],
    )

    with (
        patch("main.run_speciesnet", side_effect=fake_run_speciesnet) as mock_run,
        patch("main.time.perf_counter") as mock_timer,
    ):
        mock_timer.side_effect = [10.0, 11.0, 16.0, 17.0, 19.0, 20.0]
        main_returncode = main()
        captured = capsys.readouterr()

    mock_run.assert_called_once()
    assert main_returncode == 0
    assert output_directory.exists()
    assert (output_directory / "predictions.json").exists()
    assert "1600.jpg" in captured.out
    assert "SUMMARY" in captured.out
    assert captured.err == ""
    assert "PERFORMANCE" in captured.out
    assert "Inference Time: 5.000s" in captured.out
    assert "Processing Time: 2.000s" in captured.out
    assert "Total Time: 10.000s" in captured.out
    assert "Image Count" in captured.out
    assert "Images per Second" in captured.out


def test_main_missing_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_directory = tmp_path / "input"

    monkeypatch.setattr(sys, "argv", ["src/main.py", "-i", str(input_directory)])

    with patch("main.run_speciesnet") as mock_run:
        main_returncode = main()
        captured = capsys.readouterr()

    mock_run.assert_not_called()
    assert main_returncode == 1
    assert captured.err != ""
    assert "SUMMARY" not in captured.out


def test_main_missing_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    file = tmp_path / "missing.json"

    monkeypatch.setattr(sys, "argv", ["src/main.py", "-p", str(file)])

    main_returncode = main()
    captured = capsys.readouterr()

    assert main_returncode == 1
    assert captured.err != ""
    assert "SUMMARY" not in captured.out


def test_main_inference_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small_full_prediction: dict[str, object],
) -> None:
    input_directory = tmp_path / "input"
    input_directory.mkdir()
    output_directory = tmp_path / "output"
    output_directory.mkdir()

    file = output_directory / "predictions.json"
    json_info = json.dumps(small_full_prediction)
    file.write_text(json_info)

    command: list[str] = [
        sys.executable,
        "-m",
        "speciesnet.scripts.run_model",
        "--folders",
        "/input",
        "--predictions_json",
        "output/predictions.json",
    ]

    monkeypatch.setattr(
        sys,
        "argv",
        ["src/main.py", "-i", str(input_directory), "-o", str(output_directory)],
    )

    with (
        patch(
            "main.run_speciesnet", side_effect=subprocess.CalledProcessError(7, command)
        ),
        patch("main.load_predictions") as mock_load,
    ):
        main_returncode = main()
        captured = capsys.readouterr()

    mock_load.assert_not_called()
    assert main_returncode == 7
    assert captured.err != ""
    assert "SUMMARY" not in captured.out
    assert "TRAIL AI" not in captured.out


def test_main_missing_generated_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_directory = tmp_path / "input"
    input_directory.mkdir()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["src/main.py", "-i", str(input_directory)])

    with patch("main.run_speciesnet") as mock_run:
        main_returncode = main()
        captured = capsys.readouterr()

    mock_run.assert_called_once()
    assert (tmp_path / "output").exists()
    assert not (tmp_path / "output/predictions.json").exists()
    assert main_returncode == 1
    assert captured.err != ""
