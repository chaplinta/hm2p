"""Tests for the command-line options of ``scripts/upload_to_s3.py`` (nothing is uploaded)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import upload_to_s3 as up  # noqa: E402


def test_profile_help_names_the_default_in_use(monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")  # no line break inside the help text
    text = " ".join(up.build_parser().format_help().split())
    assert f"AWS CLI profile (default: {up.DEFAULT_PROFILE})." in text
    assert "h2mp" not in text


def test_parser_defaults() -> None:
    args = up.build_parser().parse_args([])
    assert args.profile == up.DEFAULT_PROFILE == "hm2p-agent"
    assert not args.dry_run and not args.yes and args.session is None


def test_parser_options() -> None:
    args = up.build_parser().parse_args(
        ["--dry-run", "--profile", "other", "--session", "20990101_10_00_00_0000001", "-y"]
    )
    assert args.dry_run and args.yes and args.profile == "other"
    assert args.session == "20990101_10_00_00_0000001"
