"""Tests for the checks on training labels (small made-up labels only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hm2p.pose import label_checks as lc

# A mouse seen from above, nose up in the image (y points down): its left ear is
# on the left of the image.
MOUSE = {
    "nose_tip": (100.0, 50.0),
    "left_ear": (90.0, 65.0),
    "right_ear": (110.0, 65.0),
    "head_midpoint": (100.0, 62.0),
    "neck": (100.0, 75.0),
    "mid_back": (100.0, 90.0),
    "mouse_center": (100.0, 105.0),
    "tail_base": (100.0, 130.0),
}


def make_labels(n: int = 12, **changes: dict[int, tuple[float, float]]) -> pd.DataFrame:
    """Labels of n frames, the mouse moving a little, with some keypoints replaced."""
    rng = np.random.default_rng(0)
    cols = pd.MultiIndex.from_product([lc.KEYPOINTS, ["x", "y"]])
    out = pd.DataFrame(index=pd.Index([f"frame_{i:06d}.png" for i in range(n)]), columns=cols)
    size = np.linspace(0.95, 1.05, n)  # apparent size of the mouse, even spread
    for i in range(n):
        shift = rng.uniform(-30, 30, 2)
        for k, xy in MOUSE.items():
            point = np.array(changes.get(k, {}).get(i, xy)) * size[i] + shift
            out.loc[out.index[i], (k, "x")], out.loc[out.index[i], (k, "y")] = point
    return out.astype(float)


def write_label_file(folder: Path, labels: pd.DataFrame) -> Path:
    """The same labels as DeepLabCut stores them (three-level rows and columns)."""
    folder.mkdir(parents=True)
    raw = labels.copy()
    raw.columns = pd.MultiIndex.from_tuples(
        [("tristan", k, c) for k, c in labels.columns], names=["scorer", "bodyparts", "coords"]
    )
    raw.index = pd.MultiIndex.from_tuples([("labeled-data", folder.name, f) for f in labels.index])
    path = folder / "CollectedData_tristan.h5"
    raw.to_hdf(path, key="df_with_missing", mode="w")
    return path


def failed(table: pd.DataFrame, frame: int) -> set[str]:
    row = table[table["frame"] == f"frame_{frame:06d}.png"].iloc[0]
    return {c for c in lc.CHECKS if row[c]}


def test_good_labels_pass() -> None:
    table = lc.check_labels({"rec": make_labels()})
    assert len(table) == 12
    assert table["n_failed"].sum() == 0
    assert (table["missing"] == "").all()


def test_exchanged_ears_found_in_that_frame_only() -> None:
    labels = make_labels(left_ear={3: MOUSE["right_ear"]}, right_ear={3: MOUSE["left_ear"]})
    table = lc.check_labels({"rec": labels})
    assert "ear_swap" in failed(table, 3)
    assert int(table["ear_swap"].sum()) == 1


def test_exchanged_ears_found_in_a_recording_with_few_frames() -> None:
    few = make_labels(n=2, left_ear={1: MOUSE["right_ear"]}, right_ear={1: MOUSE["left_ear"]})
    table = lc.check_labels({"many": make_labels(), "few": few})
    assert table.loc[table["ear_swap"], ["recording", "frame"]].to_numpy().tolist() == [
        ["few", "frame_000001.png"]
    ]


@pytest.mark.parametrize(
    ("keypoint", "where", "check"),
    [
        ("left_ear", (40.0, 65.0), "ear_distance"),
        ("tail_base", (100.0, 260.0), "body_length"),
        ("head_midpoint", (100.0, 85.0), "head_outside"),
        ("neck", (100.0, 60.0), "neck_inside"),
        ("left_ear", (98.0, 65.0), "ear_asymmetry"),
        ("mid_back", (100.0, 120.0), "body_order"),
    ],
)
def test_misplaced_keypoint_is_flagged(
    keypoint: str, where: tuple[float, float], check: str
) -> None:
    table = lc.check_labels({"rec": make_labels(**{keypoint: {5: where}})})
    assert check in failed(table, 5)
    assert not failed(table, 6)


def test_missing_keypoint_is_listed_and_not_counted_as_failed() -> None:
    labels = make_labels()
    labels.loc["frame_000002.png", [("left_ear", "x"), ("left_ear", "y")]] = np.nan
    table = lc.check_labels({"rec": labels})
    row = table[table["frame"] == "frame_000002.png"].iloc[0]
    assert row["missing"] == "left_ear"
    assert row["n_failed"] == 0


def test_keypoint_absent_from_the_file() -> None:
    labels = make_labels().drop(columns=["neck"], level=0)
    table = lc.check_labels({"rec": labels})
    assert (table["missing"] == "neck").all()
    assert table["n_failed"].sum() == 0


def test_body_axis_falls_back_frame_by_frame() -> None:
    labels = make_labels()
    labels.loc["frame_000001.png", [("head_midpoint", "x"), ("head_midpoint", "y")]] = np.nan
    front, back = lc.body_axis(labels)
    assert back[0][0] == labels[("head_midpoint", "x")].iloc[0]
    assert back[1][1] == labels[("neck", "y")].iloc[1]
    assert front[1][1] == labels[("nose_tip", "y")].iloc[1]


def test_body_axis_missing_when_no_pair() -> None:
    labels = make_labels()
    labels.loc["frame_000001.png"] = np.nan
    front, back = lc.body_axis(labels)
    assert np.isnan(front[0][1])
    assert np.isnan(back[0][1])


def test_read_label_folder(tmp_path: Path) -> None:
    labels = make_labels()
    labels.iloc[4] = np.nan
    write_label_file(tmp_path / "rec_a", labels)
    write_label_file(tmp_path / "rec_empty", labels.iloc[[4]])
    (tmp_path / "rec_without_labels").mkdir()
    got = lc.read_label_folder(tmp_path)
    assert list(got) == ["rec_a"]
    assert len(got["rec_a"]) == 11
    assert got["rec_a"].index[0] == "frame_000000.png"
    np.testing.assert_allclose(got["rec_a"][("neck", "x")].iloc[0], labels[("neck", "x")].iloc[0])


def test_summary_counts() -> None:
    labels = make_labels(left_ear={3: MOUSE["right_ear"]}, right_ear={3: MOUSE["left_ear"]})
    text = lc.summarise(lc.check_labels({"rec": labels}))
    assert "12 labelled frames in 1 recordings" in text
    assert "1 (" in text


def test_no_labels() -> None:
    table = lc.check_labels({})
    assert table.empty
    assert lc.summarise(table) == "No labelled frames found."


def _script():  # noqa: ANN202
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    path = scripts / "labelling" / "check_training_labels.py"
    spec = importlib.util.spec_from_file_location("check_training_labels", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_lists_frames_and_leaves_the_labels_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = make_labels(left_ear={3: MOUSE["right_ear"]}, right_ear={3: MOUSE["left_ear"]})
    path = write_label_file(tmp_path / "ld" / "rec", labels)
    before = path.read_bytes()
    out = tmp_path / "table.csv"
    assert _script().main(["--labeled-data", str(tmp_path / "ld"), "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "frame_000003.png" in text
    assert "ear_swap" in text
    assert len(pd.read_csv(out)) == 12
    assert path.read_bytes() == before


def test_script_without_labels_reports_it(tmp_path: Path) -> None:
    assert _script().main(["--labeled-data", str(tmp_path)]) == 1
