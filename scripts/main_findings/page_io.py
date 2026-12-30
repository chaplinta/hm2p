"""Small helpers of build.py: numbers as text, and the data blocks that the page carries."""

from __future__ import annotations

import json
import re

BLOCK = re.compile(r'<script type="application/json" id="d-(\w+)">(.*?)</script>', re.S)


def pt(p: float) -> str:
    """A p value as HTML text."""
    return "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def n1(x: float, d: int = 1) -> str:
    """A number with ``d`` decimals."""
    return f"{x:.{d}f}"


def pc(x: float, d: int = 0) -> str:
    """A share (0 to 1) as a percentage."""
    return f"{100 * x:.{d}f} %"


def span(lo: float, hi: float, d: int = 2, scale: float = 1.0, unit: str = "") -> str:
    """A range as text, each end with ``d`` decimals after multiplying by ``scale``."""
    return f"{scale * lo:.{d}f} to {scale * hi:.{d}f}{unit}".replace("-", "−")


def iv(lo: float, hi: float, d: int = 2, scale: float = 1.0, unit: str = "") -> str:
    """A 95 % interval as text; see :func:`span`."""
    return "95 % interval " + span(lo, hi, d, scale, unit)


def dirn(r: dict) -> str:
    """How many units go in the more common direction, as "a of n"."""
    return f"{max(r['n'] - r['n_higher'], r['n_higher'])} of {r['n']}"


def embed(data: dict) -> str:
    """The data as JSON script blocks, one per key, with ``</`` escaped."""
    return "".join(
        f'<script type="application/json" id="d-{k}">'
        + json.dumps(v, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        + "</script>\n"
        for k, v in data.items()
    )


def read_blocks(page: str) -> dict:
    """The data blocks of a built page; the inverse of :func:`embed`."""
    return {k: json.loads(v) for k, v in BLOCK.findall(page)}
