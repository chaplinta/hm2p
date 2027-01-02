"""Tests for ``scripts/main_findings/finding_scores.py``."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))

import finding_scores as f  # noqa: E402


def rows() -> list[tuple]:
    """One made-up finding per score, in the reverse of their order."""
    return [(s.title, f"result of {i}", "holds", f"sec{i}") for i, s in enumerate(f.SCORES, 1)][
        ::-1
    ]


@pytest.mark.parametrize("s", f.SCORES, ids=lambda s: s.title[:40])
def test_scores_are_complete(s: f.Score) -> None:
    assert s.category in f.CATEGORIES
    assert all(isinstance(v, int) and 0 <= v <= 10 for v in (s.confidence, s.interest))
    assert s.confidence_why.endswith(".") and s.interest_why.endswith(".")


def test_titles_are_unique_and_every_category_is_used() -> None:
    assert len({s.title for s in f.SCORES}) == len(f.SCORES)
    assert {s.category for s in f.SCORES} == set(f.CATEGORIES)


def test_join_puts_the_findings_in_order() -> None:
    joined = f.join(rows())
    assert [j[0] for j in joined] == list(range(1, len(f.SCORES) + 1))
    assert all(r == f"result of {i}" and sec == f"sec{i}" for i, _, r, _, sec in joined)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda r: [*r, ("A new finding", "x", "holds", "s")],
            "Without a score: .'A new finding'",
        ),
        (lambda r: r[1:], "not on the page: .'The rise in activity"),
        (lambda r: [*r, r[0]], "on the page twice: 1"),
    ],
)
def test_join_stops_when_findings_and_scores_disagree(change, message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        f.join(change(rows()))


def test_score_cell_escapes_the_reason() -> None:
    cell = f.score_cell("Interest", 7, 'a "quoted" <reason>')
    assert "Interest 7 of 10\na &quot;quoted&quot; &lt;reason&gt;" in cell
    assert "--v:7" in cell and ">7</span>" in cell


def test_table_carries_what_the_page_script_sorts_by() -> None:
    html = f.table(rows(), lambda k: f"<i>{k}</i>", ["maybe", "holds"])
    body = re.findall(r"<tr data-.*?</tr>", html, re.S)
    assert len(body) == len(f.SCORES)
    for i, (tr, s) in enumerate(zip(body, f.SCORES, strict=True), 1):
        assert f'data-order="{i}"' in tr and f'href="#sec{i}"' in tr and "<i>holds</i>" in tr
        assert f'data-category="{f.CATEGORIES.index(s.category)}"' in tr
        assert f'data-confidence="{s.confidence}" data-interest="{s.interest}"' in tr
        assert 'data-firm="1"' in tr and tr.count("<td") == len(f.HEADS)
    keys = re.findall(r'data-k="(\w+)" data-first="(-?1)"', html)
    assert keys == [(k, str(d)) for k, _, d, _ in f.HEADS if k]
