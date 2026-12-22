from pathlib import Path


def validate_input_directory(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError("Directory does not exist.")

    if not path.is_dir():
        raise NotADirectoryError("Path is not a directory.")


def validate_predictions_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError("File does not exist.")

    if path.is_dir():
        raise IsADirectoryError("File is a directory.")

    if path.suffix != ".json":
        raise ValueError("File is not .json.")


def prepare_output_directory(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            return
        else:
            raise NotADirectoryError("Path is not a directory.")
    else:
        path.mkdir(parents=True)
