"""Tests for ``scripts/main_findings/page_io.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import page_io as p  # noqa: E402


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0002, "p &lt; 0.001"),
        (0.001, "p = 0.001"),
        (0.0361, "p = 0.036"),
        (0.1, "p = 0.10"),
        (0.528, "p = 0.53"),
    ],
)
def test_pt(value: float, text: str) -> None:
    assert p.pt(value) == text


def test_numbers() -> None:
    assert p.n1(2.086) == "2.1"
    assert p.n1(1.1433, 2) == "1.14"
    assert p.pc(0.196) == "20 %"
    assert p.pc(0.0825, 1) == "8.2 %"


@pytest.mark.parametrize(("higher", "text"), [(14, "14 of 16"), (2, "14 of 16"), (8, "8 of 16")])
def test_dirn_gives_the_more_common_direction(higher: int, text: str) -> None:
    assert p.dirn({"n": 16, "n_higher": higher}) == text


def test_embed_and_read_blocks_are_inverse() -> None:
    data = {"cells": {"a": [1, 2.5, None], "t": "</script><b>Penk⁻</b>"}, "walls": []}
    blocks = p.embed(data)
    assert blocks.count("</script>") == 2  # the text of the data cannot close a block
    page = f"<html><script>let x = 1;</script>{blocks}<script>let y = 2;</script></html>"
    assert p.read_blocks(page) == data


def test_read_blocks_without_data() -> None:
    assert p.read_blocks("<html><script>let x = 1;</script></html>") == {}
