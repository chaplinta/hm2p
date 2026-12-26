"""Tests for ``scripts/build_penk_report_html.py``."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import build_penk_report_html as b  # noqa: E402


def test_load_data(tmp_path: Path) -> None:
    for n in b.REQUIRED:
        (tmp_path / f"{n}.json").write_text(json.dumps({"name": n}))
    data = b.load_data(tmp_path)
    assert set(data) == set(b.REQUIRED) and data["allen"]["name"] == "allen"
    with pytest.raises(FileNotFoundError):  # the in vivo files are not there
        b.load_data(tmp_path, b.REQUIRED + b.IN_VIVO)
    (tmp_path / "allen.json").unlink()
    with pytest.raises(FileNotFoundError):
        b.load_data(tmp_path)


def test_select_part_keeps_one_version() -> None:
    tpl = (
        "a<!--IN-VIVO-->\nmaze\n<!--/IN-VIVO-->\n<!--NO-IN-VIVO-->\nnotice\n<!--/NO-IN-VIVO-->\nb"
        "/*IN-VIVO*/draw();/*/IN-VIVO*/c<!--IN-VIVO-->more<!--/IN-VIVO-->"
    )
    assert b.select_part(tpl, in_vivo=True) == "amaze\nbdraw();cmore"
    assert b.select_part(tpl, in_vivo=False) == "anotice\nbc"
    with pytest.raises(ValueError):
        b.select_part("<!--IN-VIVO-->open", in_vivo=True)


@pytest.mark.parametrize("in_vivo", [True, False])
def test_template_parts_are_whole_pages(in_vivo: bool) -> None:
    page = b.select_part(b.TEMPLATE.read_text(), in_vivo)
    assert "IN-VIVO" not in page
    ids = re.findall(r'\bid="([\w-]+)"', page)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'href="#([\w-]+)"', page)) <= set(ids)
    assert ("event-amplitude" in page) is in_vivo
    assert "Ex vivo cells</h2>" in page and 'id="allen"' in page


def test_json_for_script_handles_nan_and_script_close() -> None:
    text = b._json_for_script({"a": float("nan"), "b": float("inf"), "c": "</script>"})
    assert "NaN" not in text and "Infinity" not in text
    assert "</script>" not in text
    assert json.loads(text.replace("<\\/", "</"))["a"] is None


def test_render_fills_markers() -> None:
    tpl = f"{b.PLOTLY_MARK}<p>{b.BUILD_MARK}</p><script>const D = {b.DATA_MARK};</script>"
    out = b.render(tpl, {"x": 1}, "2026-10-02", "var P=1;'</script>'")
    assert "2026-10-02" in out and '{"x":1}' in out
    assert out.startswith("<script>var P=1;") and out.count("</script>") == 2
    with pytest.raises(ValueError):
        b.render("<p>no markers</p>", {}, "x", "")


def test_plotly_js_is_bundled() -> None:
    assert "plotly.js" in b.plotly_js()[:500]


def test_build_label_has_date() -> None:
    assert b.build_label()[:4].isdigit()


def test_template_has_markers() -> None:
    tpl = b.TEMPLATE.read_text()
    assert b.DATA_MARK in tpl and b.BUILD_MARK in tpl and b.PLOTLY_MARK in tpl
    assert "cdnjs" not in tpl


def test_maze_layout_is_a_tree() -> None:
    m = b.maze_layout()
    assert len(m["cells"]) == 23 and len(m["edges"]) == 22
    assert {c[2] for c in m["cells"]} == {"dead_end", "t_junction", "corridor"}
