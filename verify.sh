#!/bin/bash
echo "Formatting"
ruff check --fix src tests
ruff format src tests

echo "Running mypy"
mypy --strict src tests

echo "Running tests"
pytest

echo "Checking coverage"
python -m pytest --cov=trailai --cov-report=term-missing

echo "Completed"