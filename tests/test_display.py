import pytest

from trailai.display import format_confidence


@pytest.mark.parametrize(
    "num, expected",
    [
        (0.9534, "95.34%"),
        (0.0, "0.00%"),
        (None, "N/A"),
        (0.7812, "78.12%"),
        (1.0, "100.00%"),
    ],
)
def test_format_confidence(num: float | None, expected: str) -> None:
    assert format_confidence(num) == expected
