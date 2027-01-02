"""Activity of every ROI at the junctions of the maze: light, the arm taken, peeks, retracing.

The results of strategy/ on behaviour, asked of the cells. ROIs: cell bodies, dendrites and
rejected ROIs with cell-like events (``responses/recording.py``), in all four signals. Trials are
passes through a junction or crossings of the head into an arm (tables of ``strategy/routes.py``),
compared within strata by ``junction_stats.py``. "Arms ahead": the two arms other than the one
the mouse came from. Contrasts (strata in brackets):

  light, right side   lights on minus off, passes along the right side [arm the mouse came from]
  light, left side    the same on the left side
  light, elsewhere    the same at the other junctions [junction, arm came from]
  turn in, right      turns in towards the centre minus goes straight on [arm came from, light]
  turn in, left       the same on the left side
  arm                 between the two arms ahead, any sign [junction, arm came from, light]
  way it came         at the first junction after turning round: had come to the junction by the
                      arm it now leaves by, minus had come by the third arm [junction, arm from
                      which it returns, arm it leaves by]. Both kinds make the same movement
                      through the junction; they differ only in how the mouse had come there
                      before the dead end
  peek                head crosses into an arm ahead and comes back, minus crosses and the mouse
                      enters the arm (passes without a peek) [junction, arm came from, arm, light]
  pass with a peek    passes with a peek minus without [junction, arm came from, arm out, light]
  arm of a peek       does activity differ between peeks into the two arms ahead as it does
                      between entries of them? Product of the two differences, entries without a
                      peek in 1 s after the crossing, over strata [junction, arm came from];
                      ``entries``: the same between entries of odd and of even light cycles;
                      ``peeks, arm not taken``: the mouse left the junction by another arm

Windows: ``before`` the last second before entering the junction (peek: before the crossing),
``at`` from entering to leaving (peek: the first second after the crossing), ``after`` 0.5 to
1.5 s after leaving (peek: 1 to 2 s after the crossing). For ``arm of a peek``: ``at`` as for a
peek, ``after`` from the return of the head to the junction for 1 s or until the next peek or the
end of the pass, peeks followed by an entry of the same arm left out.

Variants: ``own`` the trace as it is; ``held`` what is left of it after a regression, over all
good frames of the recording, on the behaviour of the same frame and of 0.5, 1 and 2 s before
(movement state, speed and its square, angular head velocity and its size, direction of the head
with four harmonics); ``image`` the same with the movement of the image as further regressors
(``neighbours/brain_movement.py``); ``other`` as ``held``, with trials and behaviour of a
recording of another mouse: what the test gives when activity and behaviour are unrelated.

The share of ROIs with p < 0.05 grows with the number of trials. For comparisons between mice the
contrast ``arm`` is therefore also made with 60 trials of every recording (``arm, 60 trials``:
share of 20 draws with p < 0.05).

Activity is in units of the mean of the ROI over the recording (dF/F0: its SD).

Writes to results/main-findings/junctions: rois.npz (one array over ROIs per contrast, subset,
window, variant, signal and statistic), rois.csv (the ROIs), behaviour.csv (the same contrasts on
the behaviour itself), courses.npz (mean activity around the crossings and passes, per ROI) and
map.npz (activity per square while moving, lights on and off, in the four variants; ``late``: as
``held`` without the first 20 s after each switch of the lights). Local, about a minute and a half.

Usage: PYTHONPATH=src python scripts/main_findings/junctions/activity.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
for folder in ("responses", "neighbours", "strategy", "."):
    sys.path.insert(0, str(HERE.parents[1] / folder))
import junction_stats as js  # noqa: E402
import strategy_stats as ss  # noqa: E402
from brain_movement import S2P, movement_regressors, residualise  # noqa: E402
from controls import partner  # noqa: E402
from recording import SIGNALS, WORKERS, F, load, recordings, scale  # noqa: E402
from responses_stats import aligned, bin_means  # noqa: E402
from routes import JUNCTION, MAZE, G, kinematics_dir  # noqa: E402

OUT = F / "junctions"
N_PERM, MIN_TRIALS = 500, 8  # exchanges of the labels; trials of each kind
LATE_S = 20  # left out after every switch of the lights in the map "late"
N_EQUAL, N_DRAWS = 60, 20  # trials per recording where recordings are compared, and draws
SIDE = {"right": MAZE.cell_to_idx[(5, 2)], "left": MAZE.cell_to_idx[(1, 2)]}
GRID = np.round(np.arange(-3, 4.01, 0.1), 2)
LAGS_S = (0.0, 0.5, 1.0, 2.0)
BEHAVIOUR = ("speed", "turning", "turning, size", "cos hd", "sin hd", "still")
ARMS = {int(j): sorted(int(c) for c in G.nb[int(j)]) for j in np.flatnonzero(JUNCTION)}


def first_ahead(junction, arm_in, arm) -> np.ndarray:
    """Whether ``arm`` is the first of the two arms ahead; arbitrary but fixed per stratum."""
    return np.array(
        [[q for q in ARMS[int(j)] if q != i].index(k) == 0
         for j, i, k in zip(junction, arm_in, arm, strict=True)], dtype=bool,
    )  # fmt: skip


def behaviour_of(d: dict) -> np.ndarray:
    """Behaviour of every frame on which the same contrasts are made, as rows."""
    hd = np.deg2rad(d["hd"])
    rows = [d["speed"], d["ahv"], np.abs(d["ahv"]), np.cos(hd), np.sin(hd), d["state"] == 0]
    return np.array([np.asarray(r, dtype=float) for r in rows])


def regressors(d: dict) -> np.ndarray:
    """The behaviour that is held constant, now and at the lags before: frames x regressors."""
    hd, speed, ahv = np.deg2rad(d["hd"]), d["speed"], d["ahv"] / 100
    x = np.column_stack([
        d["state"] == 1, d["state"] == 2, speed / 10, (speed / 10) ** 2, ahv, np.abs(ahv),
        *(f(k * hd) for k in range(1, 5) for f in (np.cos, np.sin)),
    ])  # fmt: skip
    return js.with_lags(np.nan_to_num(x), [int(round(k * d["fps"])) for k in LAGS_S])


def trials_of(exp_id: str) -> dict[str, pd.DataFrame]:
    """Passes, peeks into arms ahead and first junctions after turning round; times in seconds
    of the clock of the recording."""
    folder = F / "strategy"
    with h5py.File(kinematics_dir() / f"{exp_id}.kinematics.h5") as h:
        t0 = float(h["frame_times"][0])
    read = {k: pd.read_csv(folder / f"{k}.csv") for k in ("passes", "peeks", "stays")}
    p, k, s = (v[v.exp_id == exp_id].reset_index(drop=True) for v in read.values())
    for v in (p, k):
        v[["t_in", "t_out"]] += t0
    p["light"] = p.light_in > 0.5
    p["odd"] = p.cycle % 2 == 1
    k = k[k.arm != k.arm_in].merge(p[["route_index", "odd"]], on="route_index")
    k["light"] = k.light > 0.5
    ev = pd.DataFrame(ss.retrace_events(s.square, s.start, JUNCTION))
    ev = ev[ev.depth == 1].rename(columns={"at": "route_index"})
    r = p.merge(ev[["route_index", "came_by"]], on="route_index")
    r = r[(r.choice != "back") & (r.came_by != r.arm_in)].reset_index(drop=True)
    return {"passes": p, "peeks": k, "returns": r}


def contrasts(tr: dict) -> list[dict]:
    """Every contrast of two kinds of trial: names, the trials, kind, strata, windows, time."""
    p, k, r = tr["passes"], tr["peeks"], tr["returns"]
    go = p[p.choice != "back"].reset_index(drop=True)
    along = go[(go.role == "side") & (go.entry == "bar")]
    out = []

    def add(name, d, kind, strata, subsets=("all",), sign=True, windows=None):
        d = d.reset_index(drop=True)
        windows = windows or {
            "before": (d.t_in - 1, d.t_in),
            "at": (d.t_in, d.t_out),
            "after": (d.t_out + 0.5, d.t_out + 1.5),
        }
        for sub in subsets:
            m = {"all": np.ones(len(d), bool), "light": d.light, "dark": ~d.light}[sub]
            i = np.flatnonzero(m)
            if not i.size:
                continue
            out.append(dict(
                name=name, subset=sub, sign=sign, kind=np.asarray(kind(d), dtype=bool)[i],
                strata=js.codes(*[d[c].to_numpy()[i] for c in strata]), odd=d.odd.to_numpy()[i],
                windows={w: (np.asarray(a)[i], np.asarray(b)[i]) for w, (a, b) in windows.items()},
            ))  # fmt: skip

    for side, j in SIDE.items():
        d = along[along.junction == j]
        add(f"light, {side} side", d, lambda d: d.light, ["arm_in"])
        add(f"turn in, {side}", d, lambda d: d.out_is == "stem", ["arm_in", "light"],
            ("all", "light", "dark"))  # fmt: skip
    rest = go[~((go.role == "side") & (go.entry == "bar"))]
    add("light, elsewhere", rest, lambda d: d.light, ["junction", "arm_in"])
    add("arm", go, lambda d: first_ahead(d.junction, d.arm_in, d.arm_out),
        ["junction", "arm_in", "light"], ("all", "light", "dark"), sign=False)  # fmt: skip
    add("way it came", r, lambda d: d.came_by == d.arm_out, ["junction", "arm_in", "arm_out"])
    add("pass with a peek", go, lambda d: d.n_peeks > 0,
        ["junction", "arm_in", "arm_out", "light"])  # fmt: skip
    e = go[go.n_peeks == 0]
    x = pd.concat([
        k[["junction", "arm_in", "arm", "light", "odd", "t_in"]].assign(peek=True),
        e[["junction", "arm_in", "arm_out", "light", "odd", "t_out"]]
        .set_axis(["junction", "arm_in", "arm", "light", "odd", "t_in"], axis=1)
        .assign(peek=False),
    ], ignore_index=True)  # fmt: skip
    add("peek", x, lambda d: d.peek, ["junction", "arm_in", "arm", "light"],
        ("all", "light", "dark"), windows={"before": (x.t_in - 1, x.t_in), "at": (x.t_in, x.t_in + 1),
                 "after": (x.t_in + 1, x.t_in + 2)})  # fmt: skip
    return out


def arm_of_a_peek(tr: dict, mean_of) -> dict:
    """``mean_of(start, stop)`` gives the activity in trials. Returns the agreement of the
    difference between the arms in entries with that in peeks, and between entries."""
    p, k = tr["passes"], tr["peeks"]
    e = p[(p.choice != "back") & (p.n_peeks == 0)].reset_index(drop=True)
    gone = k[k.arm != k.arm_out].reset_index(drop=True)

    def made(d, arm, start, stop, use=True):
        y = mean_of(np.asarray(start), np.asarray(stop))
        ok = np.isfinite(y).all(axis=1) & use
        d, y = d[ok], y[ok]
        return (y, first_ahead(d.junction, d.arm_in, d[arm]),
                (d.junction * 100 + d.arm_in).to_numpy()), d.odd.to_numpy()  # fmt: skip

    visit, odd = made(e, "arm_out", e.t_out, e.t_out + 1)
    end = np.minimum(gone.t_out + 1, gone.t_out + gone.after_s)
    sets = {
        ("peeks", "at"): made(k, "arm", k.t_in, k.t_in + 1),
        ("peeks, light", "at"): made(k, "arm", k.t_in, k.t_in + 1, k.light),
        ("peeks, dark", "at"): made(k, "arm", k.t_in, k.t_in + 1, ~k.light),
        ("peeks, arm not taken", "at"): made(gone, "arm", gone.t_in, gone.t_in + 1),
        ("peeks", "after"): made(gone, "arm", gone.t_out, end),
    }
    out = {}
    for w, (s, _) in sets.items():
        few = len(s[0]) < 2 * MIN_TRIALS or len(visit[0]) < 2 * MIN_TRIALS
        out[w] = np.full(s[0].shape[1], np.nan) if few else js.shared_difference(visit, s)
    halves = [tuple(v[h] for v in visit) for h in (odd, ~odd)]
    out["entries", "at"] = js.shared_difference(*halves)
    return out


def equal_trials(y, kind, strata, odd, seed: int = 1):
    """Share of draws of ``N_EQUAL`` trials in which the two arms differ at p < 0.05; None with
    fewer usable trials."""
    i = np.flatnonzero(np.isfinite(y).all(axis=1) & js.both_kinds(strata, kind))
    if i.size < N_EQUAL:
        return None
    rng = np.random.default_rng(seed)
    hit = np.zeros(y.shape[1])
    for k in range(N_DRAWS):
        j = rng.choice(i, N_EQUAL, replace=False)
        hit += js.any_sign(y[j], kind[j], strata[j], odd[j], 200, seed + k)["p"] < 0.05
    return hit / N_DRAWS


def since_switch(light: np.ndarray) -> np.ndarray:
    """Frames since the lights last changed; the first frame counts as a change."""
    light = np.asarray(light, dtype=bool)
    at = np.arange(light.size)
    return at - np.maximum.accumulate(np.where(np.r_[True, np.diff(light)], at, 0))


def map_of(x: np.ndarray, d: dict, good: np.ndarray) -> dict[str, np.ndarray]:
    """Activity per square while moving, lights on and off; ``d``: recording of the behaviour."""
    n = x.shape[1]
    square = np.full(n, -1)
    xm, ym = d["xm"][:n], d["ym"][:n]
    ok = good & np.isin(d["state"][:n], (1, 2)) & np.isfinite(xm) & np.isfinite(ym)
    for i in np.flatnonzero(ok):
        square[i] = MAZE.cell_to_idx.get((int(xm[i]), int(ym[i])), -1)
    on, least = d["light"][:n], int(2 * d["fps"])
    return {c: bin_means(x, np.where(k, square, -1), 23, least)[0]
            for c, k in (("light", on), ("dark", ~on))}  # fmt: skip


def evaluate(x: np.ndarray, d: dict, tr: dict, good, seed: int = 1):
    """All contrasts on the traces ``x`` (rows x frames) with trials ``tr``; rows of results."""
    mid = d["t"][: x.shape[1]] - 0.5 / d["fps"]
    last = mid[-1] - 1

    def mean_of(start, stop):
        stop = np.where(stop > last, start, stop)  # beyond the recording: no frames
        return js.window_means(x, mid, start, stop, good)

    for c in contrasts(tr):
        for w, (start, stop) in c["windows"].items():
            y = mean_of(start, stop)
            ok = np.isfinite(y).all(axis=1)
            if min((ok & c["kind"]).sum(), (ok & ~c["kind"]).sum()) < MIN_TRIALS:
                continue
            f = js.two_kinds if c["sign"] else js.any_sign
            r = f(*(v[ok] for v in (y, c["kind"], c["strata"], c["odd"])), N_PERM, seed)
            if min(r["n1"], r["n0"]) >= MIN_TRIALS:
                yield c["name"], c["subset"], w, r
        if (c["name"], c["subset"]) == ("arm", "all"):
            start, stop = c["windows"]["after"]
            y = mean_of(start, stop)
            share = equal_trials(y, c["kind"], c["strata"], c["odd"], seed)
            if share is not None:
                yield "arm, 60 trials", "all", "after", dict(share=share, n1=N_EQUAL, n0=0)
    for (what, w), v in arm_of_a_peek(tr, mean_of).items():
        yield "arm of a peek", what, w, dict(cv=v, n1=0, n0=0)


def matched(x, t, at, kind, strata) -> dict:
    """Mean course of both kinds of trial, every stratum weighted by its trials of kind True."""
    use = js.both_kinds(js.codes(strata), kind)
    at, kind, s = at[use], kind[use], js.codes(strata[use])
    w = np.where(kind, 1.0, (np.bincount(s, kind) / np.maximum(np.bincount(s, ~kind), 1))[s])
    out = {}
    for k in (True, False):
        v = np.stack([aligned(row, t, at[kind == k], GRID) for row in x])  # rows, trials, grid
        ok = np.isfinite(v)
        q = w[kind == k][None, :, None] * ok
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = (np.nan_to_num(v) * q).sum(axis=1) / q.sum(axis=1)
    return out


def one(args):
    exp_id, other = args
    t0 = time.time()
    d, o = load(exp_id), load(other)
    tr, wrong = trials_of(exp_id), trials_of(other)
    good, n = d["good"], d["good"].size
    sig = {k: np.nan_to_num(d["sig"][k] / scale(k, d["sig"][k], good)[:, None]) for k in SIGNALS}
    silent = {k: (d["sig"][k][:, good].std(axis=1) == 0) for k in SIGNALS}
    q = exp_id.split("_")
    plane = S2P / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    _, reg = movement_regressors(np.load(plane / "ops.npy", allow_pickle=True).item())
    m = min(n, o["good"].size)
    both = good[:m] & o["good"][:m]
    x = np.vstack([sig[k] for k in SIGNALS])
    z, zo = regressors(d), regressors(o)[:m]
    sets = {
        "own": (x, d, tr, good),
        "held": (residualise(x, z, good)[0], d, tr, good),
        "image": (residualise(x, np.hstack([z, reg]), good)[0], d, tr, good),
        "other": (residualise(x[:, :m], zo, both)[0], o, wrong, both),
    }
    res, trials = {}, []
    for variant, args in sets.items():
        for c, sub, w, r in evaluate(*args):
            for stat in ("d", "p", "cv", "share"):
                if stat not in r:
                    continue
                for name, v in zip(SIGNALS, np.split(r[stat], len(SIGNALS)), strict=True):
                    key = "|".join((c, sub, w, variant, name, stat))
                    res[key] = np.where(silent[name], np.nan, v)
            if variant in ("own", "other"):
                trials.append(dict(exp_id=exp_id, contrast=c, subset=sub, window=w,
                                   variant=variant, n1=r["n1"], n0=r["n0"]))  # fmt: skip
    # the same contrasts on behaviour
    b = behaviour_of(d)
    for c, sub, w, r in evaluate(np.nan_to_num(b), d, tr, good & np.isfinite(b).all(axis=0)):
        if "d" in r:
            head = dict(exp_id=exp_id, contrast=c, subset=sub, window=w, variant="behaviour")
            trials += [
                head | dict(measure=k, value=v) for k, v in zip(BEHAVIOUR, r["d"], strict=True)
            ]
    # courses
    course = {}
    cs = {(c["name"], c["subset"]): c for c in contrasts(tr)}
    for c, at in (("peek", "at"), ("light, right side", "at"), ("light, left side", "at"),
                  ("way it came", "at")):  # fmt: skip
        k = cs[c, "all"]
        if min(k["kind"].sum(), (~k["kind"]).sum()) < MIN_TRIALS:
            continue
        for name in SIGNALS:
            v = np.where(good, sig[name], np.nan)
            for kind, y in matched(v, d["t"] - 0.5 / d["fps"], k["windows"][at][0], k["kind"],
                                   k["strata"]).items():  # fmt: skip
                course["|".join((c, str(kind), name))] = y
    maps = {}
    late = good & (since_switch(d["light"]) >= LATE_S * d["fps"])
    for variant, (v, b, _, ok) in (sets | {"late": (sets["held"][0], d, tr, late)}).items():
        for c, m in map_of(v, b, ok).items():
            for name, part in zip(SIGNALS, np.split(m, len(SIGNALS)), strict=True):
                maps[f"{variant}|{c}|{name}"] = part
    print(exp_id, len(d["ident"]), "ROIs", round(time.time() - t0), "s", flush=True)
    return d["ident"], res, trials, course, maps


def stack(parts: list[dict], sizes: list[int]) -> dict[str, np.ndarray]:
    """One array over all ROIs per key; NaN for the recordings that lack the key."""
    keys = dict.fromkeys(k for p in parts for k in p)
    out = {}
    for k in keys:
        shape = next(p[k].shape[1:] for p in parts if k in p)
        out[k] = np.concatenate(
            [p.get(k, np.full((n, *shape), np.nan)) for p, n in zip(parts, sizes, strict=True)]
        ).astype(np.float32)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    every = [r["exp_id"] for r in recordings()]
    jobs = [(e, partner(e, every)) for e in every]
    if sys.argv[1:]:  # one recording, to time it; writes nothing
        ident, res, trials, course, maps = one(jobs[int(sys.argv[1])])
        print(len(res), "arrays", len(trials), len(course), len(maps))
        return
    with ProcessPoolExecutor(WORKERS) as ex:
        done = list(ex.map(one, jobs))
    sizes = [len(r[0]) for r in done]
    pd.concat([r[0] for r in done], ignore_index=True).to_csv(OUT / "rois.csv", index=False)
    np.savez_compressed(OUT / "rois.npz", **stack([r[1] for r in done], sizes))
    pd.DataFrame([t for r in done for t in r[2]]).to_csv(OUT / "behaviour.csv", index=False)
    np.savez_compressed(OUT / "courses.npz", grid=GRID, **stack([r[3] for r in done], sizes))
    np.savez_compressed(OUT / "map.npz", **stack([r[4] for r in done], sizes))


if __name__ == "__main__":
    main()
