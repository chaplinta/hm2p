"""Tests for scripts/reports/build_qc_reports_html.py (synthetic report data only)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "reports"))

from build_qc_reports_html import (  # noqa: E402
    QCCSS_MARK,
    QCJS_MARK,
    REPORTS,
    asset_js,
    asset_key,
    build_assets,
    build_label,
    build_page,
    data_from_page,
    json_safe,
    load_session_flags,
    page_template,
    plotly_js,
    refresh_session_flags,
)

from tests.qc.report_fixtures import DOCS  # noqa: E402


@pytest.mark.parametrize("name", REPORTS)
def test_template_inlines_shared_parts(name):
    tpl = page_template(name)
    assert QCCSS_MARK not in tpl and QCJS_MARK not in tpl
    assert "const QC = (() =>" in tpl
    assert "/*__DATA__*/null" in tpl


@pytest.mark.parametrize("name", REPORTS)
def test_build_page_fills_every_placeholder(name):
    html = build_page(name, DOCS[name](), "test-build", "/* plotly */")
    for mark in (
        "/*__DATA__*/null",
        "__BUILD__",
        "<!--__PLOTLY__-->",
        "<!--__CSS__-->",
        QCCSS_MARK,
        QCJS_MARK,
    ):
        assert mark not in html
    assert html.startswith("<!doctype html>")
    assert f'QC.nav("qc-{name}.html")' in html  # navigation is built at load time
    assert (
        "https://" not in html.split("<script>")[0].split("<style>")[0]
    )  # no external resources in <head>


def test_json_safe_replaces_non_finite_but_keeps_strings():
    out = json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": "NaNInfinity", "d": (2.0,)})
    assert out == {"a": None, "b": [1.0, None], "c": "NaNInfinity", "d": [2.0]}


def test_strings_containing_nan_letters_survive_build():
    # base64 traces can contain "NaN"; the shared results-page serialiser would corrupt them
    html = build_page("tracking", {"sessions": [], "probe": "xxNaNInfinityxx"}, "b", "")
    assert "xxNaNInfinityxx" in html


def test_missing_placeholder_raises(tmp_path):
    (tmp_path / "qc_x.html").write_text("<html></html>")
    (tmp_path / "qc_common.css").write_text("")
    (tmp_path / "qc_common.js").write_text("")
    with pytest.raises(ValueError):
        page_template("x", tmp_path)


def test_asset_key_matches_js_rule():
    assert asset_key("20210823_16_59_50_1114353") == "20210823_16_59_50_1114353"
    assert asset_key("syll 3/a") == "syll_3_a"


def test_asset_js_registers_payload():
    import json

    js = asset_js("rois", "s 1", {"a": [1.0, float("nan")], "t": "</script>"})
    assert js.startswith("window.QC_ASSETS=window.QC_ASSETS||{};")
    name, payload = js.split("window.QC_ASSETS[", 1)[1].split("]=", 1)
    assert json.loads(name) == "rois/s_1"
    assert "</script" not in payload
    body = json.loads(payload.rstrip(";\n").replace("<\\/", "</"))
    assert body == {"a": [1.0, None], "t": "</script>"}


def test_build_assets_writes_and_prunes(tmp_path):
    import json

    data_dir = tmp_path / "qc" / "data"
    src = tmp_path / "qc" / "assets" / "rois"
    src.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    (src / "a.json").write_text(json.dumps({"x": 1}))
    out = tmp_path / "docs"
    stale = out / "assets" / "rois" / "old.js"
    stale.parent.mkdir(parents=True)
    stale.write_text("x")
    assert build_assets("rois", data_dir, out) == 1
    assert (out / "assets" / "rois" / "a.js").exists()
    assert not stale.exists()
    assert build_assets("tracking", data_dir, out) == 0


def test_extra_asset_folders_are_known_reports_with_distinct_names():
    from build_qc_reports_html import EXTRA_ASSETS

    assert set(EXTRA_ASSETS) <= set(REPORTS)
    extra = [f for fs in EXTRA_ASSETS.values() for f in fs]
    assert len(extra) == len(set(extra)) and not set(extra) & set(REPORTS)
    assert "rois_all" in EXTRA_ASSETS["rois"]


def test_load_signoff_selects_stage_and_defaults(tmp_path):
    from build_qc_reports_html import SIGNOFF_STAGE, load_signoff

    sheet = tmp_path / "qc_signoff.csv"
    sheet.write_text(
        "exp_index,exp_id,stage,status,date_checked,output_key,output_last_modified_utc,notes\n"
        "1,s1,tracking,pass,2099-01-02,k,t,looks fine\n"
        "1,s1,suite2p,fail,2099-01-03,k,t,\n"
        "2,s2,tracking,,,k,t,\n"
    )
    got = load_signoff(sheet, "tracking")
    assert got == {
        "s1": {"status": "pass", "date_checked": "2099-01-02", "notes": "looks fine"},
        "s2": {"status": "not_checked", "date_checked": "", "notes": ""},
    }
    assert load_signoff(sheet, "suite2p")["s1"]["status"] == "fail"
    assert load_signoff(tmp_path / "missing.csv", "tracking") == {}
    assert set(SIGNOFF_STAGE) == set(REPORTS)


def test_sync_page_has_checks_signoff_and_exclude_column():
    data = DOCS["sync"]()
    data["signoff"] = {}
    html = build_page("sync", data, "test-build", "/* plotly */")
    for needle in (
        "QC.signoffChip",
        "QC.excludeCol",
        "plot-tl",
        "Sign-off criteria",
        "light_step",
    ):
        assert needle in html
    for name in ("tracking", "rois"):
        assert 'QC.excludeCol(s => nLevel(s, "bad"))' in page_template(name)


def test_behaviour_page_has_the_route_plots_the_references_and_the_movement_signoff():
    from build_qc_reports_html import SIGNOFF_STAGE

    data = DOCS["behaviour"]()
    data["signoff"] = {}
    html = build_page("behaviour", data, "test-build", "/* plotly */")
    for needle in (
        'id="summary"',
        "Summary and assessment",
        "plot-map",
        "plot-route",
        "plot-disc",
        "plot-choice",
        "drawAcross",
        "Movement sign-off",
        "Methods &amp; References",
        "doi:10.7554/eLife.66175",
        "doi:10.1162/089976603321780272",
        "doi:10.2307/3001968",
    ):
        assert needle in html
    assert SIGNOFF_STAGE["behaviour"] == "movement"  # the route is made from the stage 3 output
    assert '["qc-behaviour.html", "Maze route"]' in html  # the page is in the shared navigation
    built = data_from_page(html)
    assert len(built["maze"]["cells"]) == 23 and built["across"]["comparisons"]


def test_templates_have_summary_wide_layout_and_browser():
    trk, roi = page_template("tracking"), page_template("rois")
    others = [page_template(n) for n in ("sync", "movement", "spikes", "syllables")]
    for tpl in (trk, roi, *others):
        assert 'id="summary"' in tpl and "Summary and assessment" in tpl
        assert ".page { max-width: none;" in tpl
        # the shared styles end inside one <style> element
        assert tpl.count("</style>") == tpl.count("<style>")
    for needle in ('id="browse"', "brStep", 'QC.loadAsset("rois_all"', "decodeU8", 'id="crop-r"'):
        assert needle in roi
    assert 'id="traces"' not in roi  # the trace plot lives in the browser


@pytest.mark.parametrize("name", ["movement", "spikes", "syllables"])
def test_movement_spikes_syllables_pages_have_signoff_and_exclude_column(name):
    data = DOCS[name]()
    data["signoff"] = {}
    html = build_page(name, data, "test-build", "/* plotly */")
    for needle in ("QC.signoffChip", "QC.excludeCol", "Sign-off criteria", "flagsOf"):
        assert needle in html


def test_rois_page_has_suite2p_checks_and_signoff():
    data = DOCS["rois"]()
    data["signoff"] = {
        data["sessions"][0]["exp_id"]: {"status": "fail", "date_checked": "", "notes": ""}
    }
    html = build_page("rois", data, "test-build", "/* plotly */")
    for needle in ("QC.signoffChip", "tbl-s2p", "S2P_COLS", "Sign-off criteria", "somaFailFrac"):
        assert needle in html


def test_tracking_page_reads_signoff_and_consistency():
    data = DOCS["tracking"]()
    data["signoff"] = {
        data["sessions"][0]["exp_id"]: {"status": "pass", "date_checked": "", "notes": ""}
    }
    html = build_page("tracking", data, "test-build", "/* plotly */")
    for needle in ("QC.signoffChip", "tbl-jumps", "tbl-off", "tbl-cons", "Sign-off criteria"):
        assert needle in html


def _sheet(tmp_path, rows):
    path = tmp_path / "experiments.csv"
    lines = ["exp_id,primary_exp,exclude,Notes"] + [",".join(r) for r in rows]
    path.write_text("\r\n".join(lines))  # the sheet has CRLF line endings
    return path


def test_load_session_flags(tmp_path):
    path = _sheet(
        tmp_path,
        [("a", "1", "0", '"first, with a comma"'), ("b", "0", "1", ""), ("", "1", "1", "x")],
    )
    flags = load_session_flags(path)
    assert flags == {
        "a": {"exclude": False, "primary": True, "notes": "first, with a comma"},
        "b": {"exclude": True, "primary": False, "notes": None},
    }
    assert load_session_flags(tmp_path / "absent.csv") == {}


def test_refresh_session_flags_updates_listed_sessions_only(tmp_path):
    flags = load_session_flags(
        _sheet(tmp_path, [("a", "0", "1", "now excluded"), ("b", "1", "0", "")])
    )
    data = {
        "sessions": [
            {
                "exp_id": "a",
                "exclude": False,
                "primary": True,
                "notes": "old",
                "summary": {"n": 1},
            },
            {"exp_id": "b", "exclude": False, "primary": True, "notes": None},
            {"exp_id": "c", "exclude": True, "primary": False, "notes": "not in the sheet"},
        ]
    }
    assert refresh_session_flags(data, flags) == 1  # b is unchanged, c is not listed
    a, b, c = data["sessions"]
    assert (a["exclude"], a["primary"], a["notes"]) == (True, False, "now excluded")
    assert a["summary"] == {"n": 1}
    assert (b["exclude"], b["primary"], b["notes"]) == (False, True, None)
    assert c["notes"] == "not in the sheet"
    assert refresh_session_flags({}, flags) == 0


@pytest.mark.parametrize("name", REPORTS)
def test_data_from_page_returns_what_was_built(name):
    data = {
        "report": name,
        "sessions": [
            {"exp_id": "a", "notes": "ends a tag </script> and has NaN; x = {1}", "v": [1.5, None]}
        ],
        "signoff": {},
    }
    html = build_page(name, data, "build-label", "/* plotly */")
    assert data_from_page(html) == data


def test_data_from_page_rejects_a_page_without_data():
    with pytest.raises(ValueError):
        data_from_page("<html><body>no data</body></html>")
    with pytest.raises(ValueError):
        data_from_page("<script>const DATA = [1, 2];</script>")


def test_somadend_page_has_the_sheet_the_viewer_and_the_references():
    data = DOCS["somadend"]()
    data["signoff"] = {}
    html = build_page("somadend", data, "test-build", "/* plotly */")
    for needle in (
        'id="summary"',
        "Summary and assessment",
        "sheet-grid",
        "plot-tr",
        "pair-table",
        "Warning levels",
        'QC.loadAsset("somadend", u.key)',
        "doi:10.1152/jn.00633.2011",
        "doi:10.7554/eLife.49145",
        "doi:10.1016/j.neuron.2019.05.014",
        "doi:10.1016/j.neuron.2019.10.016",
        "doi:10.1101/061507",
    ):
        assert needle in html
    assert '["qc-somadend.html", "Soma and dendrite"]' in html  # in the shared navigation
    built = data_from_page(html)
    assert built["units"][0]["dends"] == [7] and built["pairs"][0]["frac_dend"] == 0.83
    assert len(built["units"][0]["outlines"]["3"]) == 1


def test_plotly_js_is_bundled() -> None:
    assert "plotly.js" in plotly_js()[:500]


def test_build_label_starts_with_the_date() -> None:
    assert re.match(r"\d{4}-\d{2}-\d{2}", build_label())


def test_page_style_is_plain_css() -> None:
    css = (REPO / "scripts" / "reports" / "templates" / "page.css").read_text()
    assert ":root" in css and "<" not in css
