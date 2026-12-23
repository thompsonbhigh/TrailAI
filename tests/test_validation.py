from pathlib import Path

import pytest

from trailai.validation import (
    prepare_output_directory,
    validate_input_directory,
    validate_predictions_file,
)


class TestInputDirectory:
    def test_valid_input_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "dir"
        directory.mkdir()

        validate_input_directory(directory)

    def test_missing_input_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "dir"

        with pytest.raises(FileNotFoundError):
            validate_input_directory(directory)

    def test_input_directory_is_file(self, tmp_path: Path) -> None:
        file = tmp_path / "file.json"
        file.touch()

        with pytest.raises(NotADirectoryError):
            validate_input_directory(file)


class TestPredictionsFile:
    def test_valid_predictions_file(self, tmp_path: Path) -> None:
        file = tmp_path / "file.json"
        file.touch()

        validate_predictions_file(file)

    def test_missing_predictions_file(self, tmp_path: Path) -> None:
        missing_file = tmp_path / "file.json"

        with pytest.raises(FileNotFoundError):
            validate_predictions_file(missing_file)

    def test_predictions_file_is_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "dir"
        directory.mkdir()

        with pytest.raises(IsADirectoryError):
            validate_predictions_file(directory)

    def test_invalid_predictions_extension(self, tmp_path: Path) -> None:
        invalid_file = tmp_path / "file.jpg"
        invalid_file.touch()

        with pytest.raises(ValueError):
            validate_predictions_file(invalid_file)


class TestOutputDirectory:
    def test_existing_output_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "output"
        directory.mkdir()
        file = directory / "file.json"
        file.touch()

        prepare_output_directory(directory)

        assert file.exists()

    def test_create_output_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "output"

        prepare_output_directory(directory)

        assert directory.is_dir()

    def test_create_nested_output_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "test" / "parents" / "output"

        prepare_output_directory(directory)

        assert directory.is_dir()

    def test_output_directory_is_file(self, tmp_path: Path) -> None:
        file = tmp_path / "file.json"
        file.touch()

        with pytest.raises(NotADirectoryError):
            prepare_output_directory(file)

    def test_output_directory_with_period(self, tmp_path: Path) -> None:
        directory = tmp_path / "output.v1"

        prepare_output_directory(directory)

        assert directory.is_dir()

    def test_output_directory_is_extensionless_file(self, tmp_path: Path) -> None:
        file = tmp_path / "file"
        file.touch()

        with pytest.raises(NotADirectoryError):
            prepare_output_directory(file)
