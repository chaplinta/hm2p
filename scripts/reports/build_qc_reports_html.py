#!/usr/bin/env python3
"""Build the standalone data-quality and behaviour report pages.

Reads ``results/qc/data/{tracking,movement,behaviour,syllables,rois,spikes,events,sync}.json``
(written by ``scripts/reports/make_qc_reports.py``) and ``somadend.json`` (written by
``scripts/main_findings/somadend/qc_page.py``) and writes
``reports/qc/qc-{name}.html``. Each page embeds its data, Plotly.js (copied from
the installed ``plotly`` package), the page style ``scripts/reports/templates/page.css``
and the QC helpers in ``scripts/reports/templates/qc_common.{css,js}``, so it opens
offline from ``file://``. The pages link to each other by relative path
and should stay in the same folder.

Usage
-----
    python scripts/reports/make_qc_reports.py
    python scripts/reports/build_qc_reports_html.py               # all pages with data
    python scripts/reports/build_qc_reports_html.py --reports tracking
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = REPO / "scripts" / "reports" / "templates"
DATA_DIR = REPO / "results" / "qc" / "data"
OUT_DIR = REPO / "reports" / "qc"
REPORTS = (
    "tracking",
    "movement",
    "behaviour",
    "syllables",
    "rois",
    "spikes",
    "events",
    "sync",
    "somadend",
)
SIGNOFF = REPO / "metadata" / "imaging" / "qc_signoff.csv"
SESSION_SHEET = REPO / "metadata" / "imaging" / "experiments.csv"
# report page -> stage name in the sign-off sheet
SIGNOFF_STAGE = {
    "tracking": "tracking",
    "movement": "movement",
    "behaviour": "movement",  # the route is made from the stage 3 output
    "syllables": "syllables",
    "rois": "suite2p",
    "spikes": "spikes",
    "events": "spikes",
    "sync": "sync",
    "somadend": "spikes",  # built on the ROIs of stage 1 and the transients of stage 4
}
# further asset folders a report loads lazily, besides the one named after it
EXTRA_ASSETS = {"rois": ("rois_all",)}
# placeholders in the templates
DATA_MARK = "/*__DATA__*/null"
BUILD_MARK = "__BUILD__"
PLOTLY_MARK = "<!--__PLOTLY__-->"
CSS_MARK = "<!--__CSS__-->"
QCCSS_MARK = "<!--__QCCSS__-->"
QCJS_MARK = "<!--__QCJS__-->"


def plotly_js() -> str:
    """The plotly.min.js that comes with the installed ``plotly`` package."""
    import plotly

    return (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text()


def build_label() -> str:
    """Date and short git commit, or the date alone outside a repository."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = ""
    return date.today().isoformat() + (f" · {sha}" if sha else "")


def load_signoff(path: Path, stage: str) -> dict[str, dict[str, str]]:
    """Rows of the sign-off sheet for one stage, keyed by ``exp_id``.

    Each value has ``status``, ``date_checked`` and ``notes``. Returns an empty
    dict when the sheet does not exist.
    """
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("stage") == stage:
                out[row["exp_id"]] = {
                    "status": row.get("status") or "not_checked",
                    "date_checked": row.get("date_checked") or "",
                    "notes": row.get("notes") or "",
                }
    return out


def load_session_flags(path: Path) -> dict[str, dict[str, Any]]:
    """``exclude``, ``primary`` and ``notes`` of each session in experiments.csv, by ``exp_id``.

    Returns an empty dict when the sheet does not exist.
    """
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            exp_id = (row.get("exp_id") or "").strip()
            if not exp_id:
                continue
            notes = (row.get("Notes") or "").strip()
            out[exp_id] = {
                "exclude": (row.get("exclude") or "").strip() == "1",
                "primary": (row.get("primary_exp") or "").strip() == "1",
                "notes": notes or None,
            }
    return out


def refresh_session_flags(data: dict, flags: dict[str, dict[str, Any]]) -> int:
    """Replace the session flags stored in report data with those of the sheet.

    The collector stores ``exclude``, ``primary`` and ``notes`` with each
    session. They are sheet entries, not measurements, so the page shows the
    sheet as it is when the page is built. Sessions the sheet does not list
    are left as they are.

    Returns the number of sessions in which a flag changed.
    """
    changed = 0
    for session in data.get("sessions", []):
        new = flags.get(session.get("exp_id", ""))
        if new is None:
            continue
        if any(session.get(k) != v for k, v in new.items()):
            changed += 1
        session.update(new)
    return changed


def data_from_page(html: str) -> dict:
    """The data embedded in a built report page.

    Used to rebuild a page whose collected data file is no longer on disk,
    for instance after a change to the session flags or the sign-off sheet.

    Raises:
        ValueError: If the page has no embedded data.
    """
    lead = "const DATA = "  # precedes the data placeholder in every template
    start = html.find(lead)
    if start < 0:
        raise ValueError("page has no embedded data")
    data, _ = json.JSONDecoder().raw_decode(html, start + len(lead))
    if not isinstance(data, dict):
        raise ValueError("page has no embedded data")
    return data


def page_template(name: str, templates: Path = TEMPLATES) -> str:
    """Report template with the shared QC stylesheet and helper script inlined."""
    tpl = (templates / f"qc_{name}.html").read_text()
    if QCCSS_MARK not in tpl or QCJS_MARK not in tpl:
        raise ValueError(f"qc_{name}.html is missing a QC placeholder")
    css = (templates / "qc_common.css").read_text()
    js = (templates / "qc_common.js").read_text()
    return tpl.replace(QCCSS_MARK, css).replace(QCJS_MARK, js)


def json_safe(o: Any) -> Any:
    """Replace non-finite floats with None, recursively.

    Done on the Python side rather than by text substitution on the JSON
    string, because the reports embed base64 traces that can contain the
    letters "NaN".
    """
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [json_safe(v) for v in o]
    return o


def build_page(name: str, data: dict, build: str, plotly: str, templates: Path = TEMPLATES) -> str:
    """Complete standalone HTML for one report."""
    text = json.dumps(json_safe(data), separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    style = f"<style>{(TEMPLATES / 'page.css').read_text()}</style>"
    tpl = page_template(name, templates).replace(CSS_MARK, style)
    if DATA_MARK not in tpl or BUILD_MARK not in tpl or PLOTLY_MARK not in tpl:
        raise ValueError(f"qc_{name}.html is missing a placeholder")
    lib = "<script>" + plotly.replace("</script", "<\\/script") + "</script>"
    return tpl.replace(DATA_MARK, text).replace(BUILD_MARK, build).replace(PLOTLY_MARK, lib)


def asset_key(key: str) -> str:
    """File-safe asset key; must match ``QC.assetKey`` in qc_common.js."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def asset_js(report: str, key: str, payload: Any) -> str:
    """Script that registers one lazily loaded asset (see ``QC.loadAsset``)."""
    text = json.dumps(json_safe(payload), separators=(",", ":"), allow_nan=False)
    text = text.replace("</", "<\\/")
    name = json.dumps(f"{report}/{asset_key(key)}")
    return f"window.QC_ASSETS=window.QC_ASSETS||{{}};window.QC_ASSETS[{name}]={text};\n"


def build_assets(report: str, data_dir: Path, out_dir: Path) -> int:
    """Wrap ``<data_dir>/assets/<report>/*.json`` into ``<out_dir>/assets/<report>/*.js``.

    Stale ``.js`` files without a matching ``.json`` are removed. Returns the
    number of assets written.
    """
    src = data_dir.parent / "assets" / report
    dst = out_dir / "assets" / report
    if not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    keys = set()
    for f in sorted(src.glob("*.json")):
        key = asset_key(f.stem)
        keys.add(key)
        (dst / f"{key}.js").write_text(asset_js(report, f.stem, json.loads(f.read_text())))
    for old in dst.glob("*.js"):
        if old.stem not in keys:
            old.unlink()
    return len(keys)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - file I/O entry point
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reports", nargs="+", choices=REPORTS, default=list(REPORTS))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--signoff", type=Path, default=SIGNOFF, help="sign-off sheet (CSV)")
    ap.add_argument(
        "--session-sheet", type=Path, default=SESSION_SHEET, help="experiments.csv (session flags)"
    )
    ap.add_argument(
        "--from-pages",
        action="store_true",
        help="for a report without a collected data file, rebuild from the data in its built page",
    )
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plotly = plotly_js()
    build = build_label()
    flags = load_session_flags(args.session_sheet)
    for name in args.reports:
        src = args.data_dir / f"{name}.json"
        page = args.out_dir / f"qc-{name}.html"
        if src.exists():
            data = json.loads(src.read_text())
        elif args.from_pages and page.exists():
            data = data_from_page(page.read_text())
            print(f"{name}: data taken from {page}")
        else:
            print(f"skip {name}: {src} not found (run scripts/reports/make_qc_reports.py)")
            continue
        # read at build time, so a sign-off or a change of a session flag does
        # not need the data re-collected
        data["signoff"] = load_signoff(args.signoff, SIGNOFF_STAGE[name])
        n_flags = refresh_session_flags(data, flags)
        if n_flags:
            print(f"  {name}: session flags updated from the sheet in {n_flags} sessions")
        html = build_page(name, data, build, plotly)
        out = args.out_dir / f"qc-{name}.html"
        out.write_text(html)
        print(f"wrote {out} ({len(html) / 1e6:.1f} MB)")
        for folder in (name, *EXTRA_ASSETS.get(name, ())):
            n_assets = build_assets(folder, args.data_dir, args.out_dir)
            if n_assets:
                print(f"  {n_assets} assets -> {args.out_dir / 'assets' / folder}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
