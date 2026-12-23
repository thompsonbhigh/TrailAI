import subprocess
import sys
from pathlib import Path


def build_speciesnet_command(
    input_directory: Path,
    predictions_file: Path,
    country: str | None = None,
    state: str | None = None,
) -> list[str]:
    command: list[str] = [sys.executable, "-m", "speciesnet.scripts.run_model"]

    command.extend(("--folders", str(input_directory)))
    command.extend(("--predictions_json", str(predictions_file)))

    if country:
        command.extend(("--country", country))

    if state:
        command.extend(("--admin1_region", state))

    return command


def run_speciesnet(command: list[str]) -> None:
    subprocess.run(command, check=True, capture_output=True, text=True)
