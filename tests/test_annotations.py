from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import numpy as np
import pytest

from tests.conftest import _resolve_annotation


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("Path", Path),
        ("np.ndarray", np.ndarray),
        ("Any", Any),
        ("None", type(None)),
        ("int | float | None", Union[int, float, None]),
        ("tuple[Path, str, int | None]", tuple[Path, str, Union[int, None]]),
        ("tuple[int, ...]", tuple[int, ...]),
    ],
)
def test_resolve_supported_annotations(annotation: str, expected: Any) -> None:
    assert _resolve_annotation(annotation, {"Path": Path}) == expected


@pytest.mark.parametrize("annotation", ["callback()", "tuple[callback()]", "np.__dict__", "custom[int]"])
def test_resolve_annotation_rejects_executable_expressions(annotation: str) -> None:
    calls = []

    def callback():
        calls.append("called")
        return int

    class Custom:
        def __class_getitem__(cls, item):
            calls.append(item)
            return int

    with pytest.raises(ValueError, match="Unsupported type annotation"):
        _resolve_annotation(annotation, {"callback": callback, "custom": Custom})
    assert calls == []


def test_resolve_annotation_preserves_existing_types() -> None:
    assert _resolve_annotation(Path, {}) is Path
