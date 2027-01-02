"""Tests of the functions of scripts/main_findings/junctions that hold no data of their own."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[2] / "scripts/main_findings/junctions"


def module(name: str):
    """Loaded by path under its own name: other analyses have files of the same name."""
    spec = importlib.util.spec_from_file_location(f"junctions_{name}", FOLDER / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


activity, tests, page_data = (module(n) for n in ("activity", "tests", "page_data"))
FPS = 10.0


def recording(n: int = 600) -> dict:
    """Behaviour of a made-up recording: still, heading 0, lights on in the first half."""
    zero = np.zeros(n)
    return dict(t=np.arange(1, n + 1) / FPS, fps=FPS, hd=zero, speed=zero.copy(), ahv=zero.copy(),
                state=np.zeros(n, int), light=np.arange(n) < n // 2, xm=zero + 0.5,
                ym=zero + 0.5)  # fmt: skip


def test_first_ahead_names_one_of_the_two_arms_ahead():
    j = next(iter(activity.ARMS))
    a, b, c = activity.ARMS[j]
    assert activity.first_ahead([j, j, j], [a, a, c], [b, c, a]).tolist() == [True, False, True]


def test_behaviour_of_and_regressors():
    d = recording(50)
    d["hd"][:] = 90
    d["ahv"][:] = -20
    b = activity.behaviour_of(d)
    assert b.shape == (len(activity.BEHAVIOUR), 50)
    assert b[:, 0] == pytest.approx([0, -20, 20, 0, 1, 1])
    assert activity.regressors(d).shape == (50, 14 * len(activity.LAGS_S))
    assert np.isfinite(activity.regressors(d | dict(hd=np.full(50, np.nan)))).all()


def test_equal_trials():
    rng = np.random.default_rng(0)
    kind, strata, odd = np.arange(200) % 2 == 0, np.zeros(200, int), np.arange(200) % 4 < 2
    y = rng.normal(size=(200, 2))
    y[kind, 0] += 3
    share = activity.equal_trials(y, kind, strata, odd)
    assert share[0] == 1 and share[1] < 0.5
    assert activity.equal_trials(y[:40], kind[:40], strata[:40], odd[:40]) is None


def test_map_of_takes_frames_in_motion_only():
    d = recording()
    x = np.where(d["light"], 2.0, 1.0)[None]
    good = np.ones(600, bool)
    assert np.isnan(activity.map_of(x, d, good)["light"]).all()
    d["state"][:] = 2
    m = activity.map_of(x[:, :500], d, good[:500])
    i = activity.MAZE.cell_to_idx[(0, 0)]
    assert (m["light"][0, i], m["dark"][0, i]) == (2.0, 1.0)
    assert np.isfinite(m["light"]).sum() == 1


def test_since_switch():
    assert activity.since_switch([1, 1, 0, 0, 0, 1]).tolist() == [0, 1, 0, 1, 2, 0]


def passes(n: int = 64) -> dict:
    """Passes of one junction from one arm, alternating between the arms ahead."""
    j = activity.SIDE["right"]
    a, b, c = activity.ARMS[j]
    i = np.arange(n)
    p = pd.DataFrame(dict(
        junction=j, arm_in=a, arm_out=np.where(i % 2 == 0, b, c), choice="left", role="side",
        entry="bar", out_is=np.where(i % 2 == 0, "stem", "bar"), light=i % 4 < 2, odd=i % 8 < 4,
        n_peeks=np.where(i % 5 == 0, 1, 0), t_in=5.0 + 4 * i, t_out=6.0 + 4 * i, came_by=b,
    ))  # fmt: skip
    k = p[p.n_peeks > 0].assign(arm=lambda d: d.arm_out, t_in=lambda d: d.t_in + 0.1,
                                t_out=lambda d: d.t_in + 0.5, after_s=0.4)  # fmt: skip
    return {"passes": p, "peeks": k.reset_index(drop=True), "returns": p}


def test_contrasts_describe_the_trials():
    cs = {(c["name"], c["subset"]): c for c in activity.contrasts(passes())}
    assert ("arm", "dark") in cs and ("light, right side", "all") in cs
    assert ("light, left side", "all") not in cs  # no passes there
    arm = cs["arm", "all"]
    assert not arm["sign"] and arm["kind"].mean() == 0.5
    start, stop = arm["windows"]["after"]
    assert start[0] == 6.5 and stop[0] == 7.5
    assert cs["peek", "all"]["kind"].sum() == 13  # every fifth pass has a peek
    assert cs["turn in, right", "light"]["kind"].size == 32


def test_evaluate_finds_an_effect_of_the_arm():
    tr = passes()
    d = recording(2700)
    x = np.random.default_rng(1).normal(size=(2, 2700))
    mid = d["t"] - 0.05
    for r in tr["passes"][tr["passes"].arm_out == tr["passes"].arm_out[0]].itertuples():
        x[0, (mid > r.t_out) & (mid < r.t_out + 1.5)] += 2
    res = {(c, s, w): r for c, s, w, r in activity.evaluate(x, d, tr, np.ones(2700, bool))}
    r = res["arm", "all", "after"]
    assert r["p"][0] < 0.01 and r["cv"][0] > 0.5
    assert res["arm, 60 trials", "all", "after"]["share"][0] == 1
    assert res["arm of a peek", "entries", "at"]["cv"].shape == (2,)


def test_matched_weights_the_strata_alike():
    t = np.arange(1000) / FPS
    x = np.where(t < 50, 1.0, 3.0)[None]
    at = np.array([10.0, 20, 30, 60, 70, 80, 85])
    kind = np.array([True, False, False, True, True, False, True])
    strata = np.array([0, 0, 0, 1, 1, 1, 1])
    m = activity.matched(x, t, at, kind, strata)
    i = len(activity.GRID) // 2
    assert m[True][0, i] == pytest.approx(m[False][0, i]) == pytest.approx(2.5)


def test_stack_fills_gaps():
    out = activity.stack([{"a": np.ones(2)}, {"a": np.zeros(1), "b": np.ones((1, 3))}], [2, 1])
    assert out["a"].tolist() == [1, 1, 0]
    assert out["b"].shape == (3, 3) and np.isnan(out["b"][:2]).all()


def roi_table(mice: int = 8, each: int = 10) -> pd.DataFrame:
    a = np.repeat([f"m{i}" for i in range(mice)], each)
    return pd.DataFrame(dict(
        exp_id=a, animal=a, celltype=np.where(np.isin(a, ["m0", "m1", "m2"]), "nonpenk", "penk"),
        group=np.tile(["soma", "dendrite"], len(a) // 2)))  # fmt: skip


def test_flags():
    assert np.array_equal(
        tests.flags(np.array([0.01, 0.5, np.nan])), [1, 0, np.nan], equal_nan=True
    )


def test_means_and_types_match_the_single_tests():
    from responses_stats import mean_test, type_test

    who = roi_table()
    v = np.random.default_rng(2).normal(0.3, 1, (80, 2))
    a, c = who.animal.to_numpy(str), who.celltype.to_numpy(str)
    both = tests.means(v, a, np.zeros(2))
    one = mean_test(v[:, 0], a)
    assert both[0]["est"] == pytest.approx(one["est"])
    assert both[0]["lo"] == pytest.approx(one["lo"], abs=0.03)
    t, u = tests.types(v, a, c)[1], type_test(v[:, 1], a, c, n_boot=2000, n_boot_shuffle=200)
    assert t["est"] == pytest.approx(u["est"]) and t["n_mice"] == [5, 3]
    assert t["p"] == pytest.approx(u["p"], abs=0.05)


def test_batches_join_measures_with_the_same_gaps():
    who = roi_table()
    v = np.random.default_rng(3).normal(size=80)
    gap = np.where(np.arange(80) < 4, np.nan, v)
    h = dict(variant="held")
    J = [(h | dict(m=i), 0.0, x) for i, x in enumerate((v, v + 1, gap))]
    J += [(dict(variant="other", m=3), 0.0, v), (h | dict(m=4), "type", v)]
    b = tests.batches(J, who)
    cells = [x for x in b if x[0] == "cells"]
    assert sorted(x[3].shape for x in cells) == [(76, 1), (80, 1), (80, 3)]
    assert all(h["variant"] == "held" for x in b if x[0] == "soma" for h in x[2])
    rows = [r for x in b for r in tests.run(x)]
    assert {r["m"] for r in rows if r["group"] == "cells"} == {0, 1, 2, 3, 4}


def test_jobs_compare_with_the_control_and_between_conditions():
    v = np.linspace(0, 1, 6)
    z = {f"{c}|{s}|after|{w}|dff|p": v for c in ("arm",) for s in ("light", "dark")
         for w in ("held", "other")}  # fmt: skip
    z |= {f"turn in, {k}|all|at|held|dff|d": v for k in ("right", "left")}
    z |= {"arm of a peek|peeks|at|held|dff|cv": v, "arm, 60 trials|all|after|held|dff|share": v}

    class Npz(dict):
        files = property(list)

    J = tests.jobs(Npz(z))
    found = {(h["contrast"], h["subset"], h["measure"], h["comparison"]) for h, *_ in J}
    assert ("arm", "light", "share", "above other") in found
    assert ("arm", "light - dark", "share", "light") in found
    assert ("turn in, right", "all", "difference", "side") in found
    assert ("arm of a peek", "peeks", "same arms", "level") in found
    share = next(x for h, _, x in J if h["contrast"] == "arm, 60 trials")
    assert np.array_equal(share, v)  # a share already, not a p value


def test_map_jobs_compare_mirror_squares():
    n = len(tests.MAZE.cell_list)
    on = np.array([[float(x >= 5) for x, _ in tests.MAZE.cell_list]] * 3)
    z = {f"{v}|{c}|{s}": on if c == "light" else np.zeros((3, n))
         for v in ("own", "held", "image", "other", "late") for c in ("light", "dark")
         for s in tests.SIGNALS}  # fmt: skip
    side = [x for h, _, x in tests.map_jobs(z)
            if h["comparison"] == "side" and h["measure"] == "lights on minus off"]  # fmt: skip
    assert len(side) == 20 and all((x == 1).all() for x in side)


def test_trials_and_tests_of_the_page():
    who = pd.DataFrame(dict(exp_id=["a", "b"], animal=["1", "1"]))
    b = pd.DataFrame(dict(exp_id=["a", "a", "b"], contrast="peek", subset="all",
                          window=["at", "after", "at"], variant="own", n1=[9, 8, 10],
                          n0=[20, 20, 30]))  # fmt: skip
    assert page_data.trials(b, who) == {"peek|all": dict(one=19, two=50, recordings=2, mice=1)}
    both = pd.DataFrame(dict(exp_id=["a", "b"], animal=["1", "2"], celltype=["penk", "nonpenk"]))
    n = page_data.passes(b.assign(contrast="arm"), both)
    assert n == dict(penk=29.0, nonpenk=40.0)
    row = dict.fromkeys(page_data.KEYS, "x") | dict(est=0.123456, lo=0.0, hi=1.0, p=0.5, q=np.nan,
               n_rois="[3, 4]", n_mice="7")  # fmt: skip
    kept = row | dict(variant="held")
    out = page_data.tests(pd.DataFrame([row, kept, row | dict(group="cells")]))
    assert set(out) == {"x|x|x|held|x|x|x|x", "x|x|x|x|x|x|cells|x"}
    assert out["x|x|x|held|x|x|x|x"] == dict(
        est=0.1235, lo=0.0, hi=1.0, p=0.5, n="3 / 4", mice="7"
    )


def test_light_map_and_courses():
    who = roi_table()
    k = np.ones(80, bool)
    z = {f"{v}|{c}|{s}": np.full((80, 23), float(c == "light")) for v in ("own", "held")
         for c in ("light", "dark") for s in page_data.SIGNALS}  # fmt: skip
    z["own|light|dff"][5:, 3] = np.nan
    m = page_data.light_map(z, who, k)
    assert m["own|dff"][3] is None and m["own|dff"][4] == 1

    class Npz(dict):
        files = property(list)

    c = page_data.courses(Npz(grid=None, **{"peek|True|dff": np.ones((80, 5))}),
                          who.animal.to_numpy(str), k)  # fmt: skip
    assert c["peek|True|dff"]["m"] == [1, 1, 1]
