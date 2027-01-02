"""What decides the arm a mouse takes at a junction: shared rules, own preferences, memory.

Every junction pass is a choice between three arms. A conditional logit gives each arm a utility,
the sum of weighted terms (``TERMS``). Two questions, both answered on choices the weights were
not fitted to:

  shared   fitted on the other mice, tested on the mouse left out. Walks of growing knowledge
           (random; with the mean rate of turning back; with the rates of each kind of step,
           ``strategy_stats.step_class``), then each group of terms added to the last.
  own      weights of one recording added to the shared model, fitted on four fifths of its
           light cycles and tested on the rest. The penalty on the own weights is chosen on
           the other mice.

  carry    own weights of place and turning from the other recordings of the same mouse,
           against those from the recordings of other mice; with the maze and with the camera
           image as the frame (two mice were recorded in both orientations).

  weights  of the shared terms with the lights on and off, with a bootstrap over mice
  shares   per recording, of left turns, outer dead ends and so on: do recordings differ by more
           than equal probabilities give (binomial draws), and do odd and even light cycles of a
           recording agree (rank correlation; the pairing of the recordings exchanged)
  rates    per recording, lights and third: how often each kind of step is taken in each
           situation, and how often the mouse heads for the left of the maze

The score is the gain in log2 probability of the arm taken (bits per choice), averaged over the
choices of a recording. Estimates over recordings with a bootstrap of mice, then recordings.

Turns, directions and the place of an arm can be told apart because the four corners are turned
or mirrored copies of one another: a left turn from the stem leads to the left of the maze in
two corners and to the right in the other two, and to the outer dead end in two and the inner
in two.

Writes choices-scores, -weights, -shares, -rates, -carried and -tests.csv to
results/main-findings/strategy. Local, under a minute.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/choices.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_stats as ss  # noqa: E402
from cell_level import cell_test  # noqa: E402
from routes import MAZE, OUT, G, load  # noqa: E402

from hm2p.maze.junctions import turn_direction  # noqa: E402

TERMS = ("left", "corner_west", "outer", "maze_west", "maze_north", "log_since", "just_left",
         "repeat_turn", "to_base")  # fmt: skip
GROUPS = {
    "turn": ("left",),
    "place": ("corner_west", "outer", "maze_west", "maze_north"),
    "time since visit": ("log_since", "just_left"),
    "repeat turn": ("repeat_turn",),
}
OWN = {**GROUPS, "main square": ("to_base",)}
EVERYTHING = [t for g in GROUPS.values() for t in g]
MIN_RATE = 5  # passes for a share
N_BOOT = 500
RIDGE = (1.0, 3.0, 10.0, 30.0, 100.0, 1000.0)
FOLDS = 5
NEAR = 6  # moves: an arm left this recently was visited on the same visit to the corner
FAR = 128  # moves: longest time since a visit that is told apart; also for never visited
SYMMETRIC = {"maze_west": -1, "maze_north": -1, "corner_west": -1}  # under a turn of 180 degrees


def table(stays: pd.DataFrame, passes: pd.DataFrame) -> dict:
    """The choices of one recording: terms of every arm, arm taken, step class, lights, cycle."""
    sq = stays.square.to_numpy()
    last: dict[int, int] = {}
    since = np.full((len(sq), G.n), np.inf)
    for i, s in enumerate(sq):  # moves since each square was last left, at every stay
        for k, v in last.items():
            since[i, k] = i - v
        last[int(s)] = i
    n = len(passes)
    x = np.zeros((n, 3, len(TERMS)))
    col = {t: i for i, t in enumerate(TERMS)}
    chosen = np.zeros(n, dtype=int)
    options = np.zeros((n, 3), dtype=int)
    previous = None  # turn of the last choice from a stem
    for r, p in enumerate(passes.itertuples()):
        j, a_in = int(p.junction), int(p.arm_in)
        cx, cy = MAZE.cell_list[j]
        for o, arm in enumerate(G.nb[j]):
            ax, ay = MAZE.cell_list[arm]
            dx, dy = ax - cx, ay - cy
            options[r, o] = arm
            if arm == a_in:
                continue
            turn = turn_direction(MAZE.cell_list[a_in], (cx, cy), (ax, ay))
            f = x[r, o]
            if p.entry == "stem":
                f[col["left"]] = {"left": 0.5, "right": -0.5}[turn]
                if previous is not None:
                    f[col["repeat_turn"]] = 0.5 if turn == previous else -0.5
            if p.role == "corner" and dx != 0:
                f[col["corner_west"]] = -0.5 * dx
                f[col["outer"]] = 0.5 * np.sign(dx * (cx - 3))
            if p.role != "corner":
                f[col["maze_west"]] = -0.5 * dx
                f[col["maze_north"]] = -0.5 * dy if p.role == "side" else 0.0
            m = min(since[int(p.route_index), arm], FAR)
            f[col["just_left"]] = float(m <= NEAR)
            f[col["log_since"]] = np.log2(max(m, NEAR) / NEAR)
        chosen[r] = G.nb[j].index(int(p.arm_out))
        if p.entry == "stem" and p.choice in ("left", "right"):
            previous = p.choice
    return dict(
        x=x, chosen=chosen, options=options,
        junction=passes.junction.to_numpy(), arm_in=passes.arm_in.to_numpy(),
        cycle=passes.cycle.to_numpy(), light=passes.light_out.to_numpy() == 1,
        since=since[passes.route_index.to_numpy()],
        steps=np.column_stack([passes.route_index, passes.arm_in, passes.junction, passes.arm_out]),
    )  # fmt: skip


def with_base(t: dict, stays: pd.DataFrame, cycles) -> np.ndarray:
    """The terms with ``to_base`` set: arms on the way to the square with most time in ``cycles``."""
    s = stays[stays.cycle.isin(cycles)]
    time = np.bincount(s.square, s.t_out - s.t_in, G.n)
    base = int(time.argmax())
    x = t["x"].copy()
    d = G.dist[:, base]
    x[:, :, TERMS.index("to_base")] = (d[t["options"]] < d[t["junction"]][:, None]) * 1.0
    return x


def structure(t: dict, rates: dict, kind: str) -> np.ndarray:
    """Log utilities of the arms of every choice in the walk ``kind`` (without other terms)."""
    u = np.zeros(t["options"].shape)
    if kind == "random":
        return u
    back = t["options"] == t["arm_in"][:, None]
    if kind == "turning back":
        b = rates["back"]
        return np.log(np.where(back, b, (1 - b) / 2))
    for i, (p, c) in enumerate(zip(t["arm_in"], t["junction"], strict=True)):
        classes = G.cls[int(p), int(c)]
        u[i] = [np.log(rates[k] / classes.count(k)) for k in classes]
    return u


def rates_of(ts: list[dict]) -> dict:
    s = np.vstack([t["steps"] for t in ts])
    return ss.class_rates(G, s) | {"back": float((s[:, 1] == s[:, 3]).mean())}


def col(terms) -> list[int]:
    return [TERMS.index(t) for t in terms]


def stack(ts, key):
    return np.concatenate([t[key] for t in ts])


def shared_fit(ts: list[dict], rates: dict, terms) -> np.ndarray:
    """Weights shared by the recordings ``ts``, with a light penalty."""
    off = np.concatenate([structure(t, rates, "kind of step") for t in ts])
    return ss.fit_logit(stack(ts, "x")[:, :, col(terms)], stack(ts, "chosen"), off, 1.0)


def own_scores(args) -> dict[tuple[str, float], np.ndarray]:
    """Log2 probability of every choice of a recording with its own weights added.

    The weights come from the other light cycles. One entry per group of terms and penalty.
    """
    t, stays, offset, sets = args
    fold = t["cycle"] % FOLDS
    out: dict[tuple[str, float], np.ndarray] = {}
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        if not te.any():
            continue
        x = with_base(t, stays, np.unique(t["cycle"][tr]))
        for g, terms in sets.items():
            for lam in RIDGE:
                w = ss.fit_logit(x[tr][:, :, col(terms)], t["chosen"][tr], offset[tr], lam)
                v = out.setdefault((g, lam), np.zeros(len(fold)))
                v[te] = ss.log2_taken(x[te][:, :, col(terms)], t["chosen"][te], offset[te], w)
    return out


def shared_weights(ts: list[dict], light: bool | None) -> np.ndarray:
    """Weights of all terms shared by the recordings, for the choices in one light condition."""
    if light is not None:
        ts = [{k: v[t["light"] == light] for k, v in t.items()} for t in ts]
    return shared_fit(ts, rates_of(ts), EVERYTHING)


def boot_weights(args) -> np.ndarray:
    """``shared_weights`` with the mice drawn with replacement; same draws for every condition."""
    by_mouse, light, n = args
    rng = np.random.default_rng(42)
    draws = [rng.integers(0, len(by_mouse), len(by_mouse)) for _ in range(n)]
    return np.array([shared_weights([t for m in d for t in by_mouse[m]], light) for d in draws])


def rates_per_recording(p: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Share of each kind of step in each situation, and of steps towards the left of the maze."""
    out = {}
    turns = p[(p.entry == "stem") & (p.choice != "back")]
    other = pd.Series(turns.choice.to_numpy()[1:] != turns.choice.to_numpy()[:-1], turns.index[1:])
    conds = {"all": p.third > 0, "light": p.light_out == 1, "dark": p.light_out == 0,
             "first third": p.third == 1, "last third": p.third == 3,
             "light, after the first cycle": (p.light_out == 1) & (p.cycle > 1),
             "dark, after the first cycle": (p.light_out == 0) & (p.cycle > 1)}  # fmt: skip
    col_of = p.junction.map(lambda j: MAZE.cell_list[j][0])
    for c, m in conds.items():
        g, x = p[m], col_of[m]
        for (role, entry), h in g.groupby(["role", "entry"]):
            if len(h) < MIN_RATE:
                continue
            out[f"back: {role} from {entry}", c] = (h.choice == "back").mean()
            if entry == "bar":
                out[f"stem: {role} from bar", c] = (h.out_is == "stem").mean() - (
                    (h.out_is == "stem") & (h.choice == "back")
                ).mean()
                out[f"straight: {role} from bar", c] = (h.choice == "straight").mean()
        ahead = g[g.choice != "back"]
        for name, v in (
            ("goes forward, from the stem", g[g.entry == "stem"].choice != "back"),
            ("goes forward, from the bar", g[g.entry == "bar"].choice != "back"),
            ("takes the stem, from the bar", ahead[ahead.entry == "bar"].out_is == "stem"),
            ("turns the other way than at the last stem", other[other.index.isin(g.index)]),
        ):  # the four turning biases of Rosenberg et al. 2021, figure 9
            if len(v) >= MIN_RATE:
                out[name, c] = v.mean()
        from_bar = ahead[(ahead.role == "side") & (ahead.entry == "bar")]
        side_x = x[from_bar.index]
        for name, k in (("right", 5), ("left", 1)):
            h = from_bar[side_x == k]
            if len(h) >= MIN_RATE:
                out[f"leaves the {name} side", c] = (h.out_is == "stem").mean()
        h = ahead[(ahead.role == "centre") & (ahead.out_dx != 0)]
        if len(h) >= MIN_RATE:
            out["to the left at the centre", c] = (h.out_dx < 0).mean()
        h = ahead[(ahead.role == "corner") & (ahead.entry == "stem")]
        if len(h) >= MIN_RATE:
            out["left of the two dead ends of a corner", c] = (h.out_dx < 0).mean()
    return out


def main() -> None:
    info, stays, passes = load()
    data = {e: table(stays[e], passes[e]) for e in info.exp_id}
    animal = dict(zip(info.exp_id, info.animal, strict=True))
    flip = dict(zip(info.exp_id, info.orientation == 180, strict=True))
    score: dict[str, dict[str, np.ndarray]] = {e: {} for e in info.exp_id}
    offset: dict[str, np.ndarray] = {}
    shared_w = {}

    # ------------------------------------------------- shared rules, mouse left out
    for a in info.animal.unique():
        train = [data[e] for e in info.exp_id if animal[e] != a]
        rates = rates_of(train)
        sets = {**{f"+ {g}": terms for g, terms in GROUPS.items()}, "+ all": EVERYTHING}
        w = {g: shared_fit(train, rates, terms) for g, terms in sets.items()}
        for e in info.exp_id[info.animal == a]:
            t = data[e]
            for kind in ("random", "turning back", "kind of step"):
                score[e][kind] = ss.log2_taken(t["x"], t["chosen"], structure(t, rates, kind), [])
            off = structure(t, rates, "kind of step")
            for g, terms in sets.items():
                score[e][g] = ss.log2_taken(t["x"][:, :, col(terms)], t["chosen"], off, w[g])
            offset[e] = off + t["x"][:, :, col(EVERYTHING)] @ w["+ all"]
        shared_w[a] = w["+ all"]

    # --------------------------------------------- own weights, light cycles left out
    sets = {**OWN, "all": tuple(TERMS)}
    with ProcessPoolExecutor(5) as ex:
        fits = ex.map(own_scores, [(t, stays[e], offset[e], sets) for e, t in data.items()])
        own = {(e, *k): v for e, f in zip(data, fits, strict=True) for k, v in f.items()}
    for g in sets:
        gain = pd.DataFrame(
            {lam: {e: (own[e, g, lam] - score[e]["+ all"]).mean() for e in data} for lam in RIDGE}
        )
        for e in data:
            others = gain.loc[[k for k in data if animal[k] != animal[e]]]
            lam = float(others.mean().idxmax())
            score[e][f"own {g}"] = own[e, g, lam]
            score[e][f"ridge {g}"] = np.full(1, lam)

    # ------------------------------- own weights from other recordings of the mouse
    side = ("left", *GROUPS["place"])
    sign = np.array([SYMMETRIC.get(k, 1) for k in side])

    def frame(e: str, kind: str) -> np.ndarray:
        x = data[e]["x"][:, :, col(side)]
        return x * sign if kind == "image" and flip[e] else x

    def carry(donors: list[str], e: str, kind: str) -> float:
        x = np.concatenate([frame(d, kind) for d in donors])
        w = ss.fit_logit(x, np.concatenate([data[d]["chosen"] for d in donors]),
                         np.concatenate([offset[d] for d in donors]), 10.0)  # fmt: skip
        new = ss.log2_taken(frame(e, kind), data[e]["chosen"], offset[e], w)
        return float((new - score[e]["+ all"]).mean())

    repeated = [a for a, n in info.animal.value_counts().items() if n > 1]
    rows = []
    for e in info.exp_id[info.animal.isin(repeated)]:
        for kind in ("maze", "image"):
            same = [d for d in data if animal[d] == animal[e] and d != e]
            other = [carry([d for d in data if animal[d] == b], e, kind)
                     for b in sorted(set(info.animal) - {animal[e]})]  # fmt: skip
            rows.append(dict(exp_id=e, animal=animal[e], frame=kind, same=carry(same, e, kind),
                             other=float(np.mean(other))))  # fmt: skip
    carried = pd.DataFrame(rows)
    carried.to_csv(OUT / "choices-carried.csv", index=False)

    # ------------------------------------------------------------------ tables
    out = []
    for e, s in score.items():
        t = data[e]
        for name, v in s.items():
            if name.startswith("ridge"):
                continue
            for c, m in (("all", np.ones(len(t["light"]), bool)), ("light", t["light"]),
                         ("dark", ~t["light"])):  # fmt: skip
                out.append(dict(exp_id=e, animal=animal[e], model=name, condition=c,
                                n=int(m.sum()), bits=float(v[m].mean()) if m.any() else np.nan))  # fmt: skip
    scores = pd.DataFrame(out)
    scores.to_csv(OUT / "choices-scores.csv", index=False)

    tests = []

    def test(name, contrast, values, animals, **k):
        r = cell_test(values, animals, statistic=np.mean)
        per = pd.Series(np.asarray(values, float)).groupby(np.asarray(animals)).mean().dropna()
        tests.append(dict(measure=name, contrast=contrast, **r, mice_above=int((per > 0).sum()),
                          mice=len(per), **k))  # fmt: skip

    wide = {c: g.pivot(index="exp_id", columns="model", values="bits")
            for c, g in scores.groupby("condition")}  # fmt: skip
    who = info.set_index("exp_id").animal
    marked = info.set_index("exp_id").tether_marked
    below = [("turning back", "random"), ("kind of step", "turning back")]
    below += [(f"+ {g}", "kind of step") for g in (*GROUPS, "all")]
    below += [(f"own {g}", "+ all") for g in sets]
    for a, b in below:
        for c, w in wide.items():
            d = w[a] - w[b]
            test(a, c, d, who[d.index])
            if c == "all":
                k = marked[d.index].to_numpy()
                test(a, "tether marked", d[k], who[d.index][k])
        d = (wide["light"][a] - wide["light"][b]) - (wide["dark"][a] - wide["dark"][b])
        test(a, "light - dark", d, who[d.index])
    for kind, g in carried.groupby("frame"):
        test("carried", f"{kind}: same mouse", g.same, g.animal)
        test("carried", f"{kind}: same - other mice", g.same - g.other, g.animal)
    pd.DataFrame(tests).to_csv(OUT / "choices-tests.csv", index=False)

    # weights shared by all mice, by lights, with a bootstrap over mice
    by_mouse = [[data[e] for e in info.exp_id[info.animal == m]] for m in info.animal.unique()]
    conds = {"all": None, "light": True, "dark": False}
    est = {c: shared_weights(list(data.values()), v) for c, v in conds.items()}
    with ProcessPoolExecutor(3) as ex:
        boots = ex.map(boot_weights, [(by_mouse, v, N_BOOT) for v in conds.values()])
        boot = dict(zip(conds, boots, strict=True))
    est["light - dark"] = est["light"] - est["dark"]
    boot["light - dark"] = boot["light"] - boot["dark"]
    rows = []
    for c, b in boot.items():
        for i, k in enumerate(EVERYTHING):
            tail = min((b[:, i] <= 0).sum(), (b[:, i] >= 0).sum())
            rows.append(dict(term=k, condition=c, weight=est[c][i], lo=np.percentile(b[:, i], 2.5),
                             hi=np.percentile(b[:, i], 97.5), p=min(1, 2 * (1 + tail) / (len(b) + 1))))  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "choices-weights.csv", index=False)

    rows = [dict(exp_id=e, animal=animal[e], measure=k, condition=c, value=v)
            for e in info.exp_id for (k, c), v in rates_per_recording(passes[e]).items()]  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "choices-rates.csv", index=False)

    # plain shares per recording: what the own weights are about
    rows = []
    for e in info.exp_id:
        p = passes[e]
        stem = p[(p.entry == "stem") & (p.choice != "back")]
        corner = stem[stem.role == "corner"]
        x = np.array([MAZE.cell_list[j][0] for j in corner.junction])
        far = np.sign(corner.out_dx * (x - 3)) > 0
        centre, side_ = p[(p.role == "centre") & (p.out_dx != 0)], stem[stem.role == "side"]
        for name, v, cyc in (
            ("left", stem.choice == "left", stem.cycle),
            ("outer", far, corner.cycle),
            ("corner_west", corner.out_dx < 0, corner.cycle),
            ("maze_west", centre.out_dx < 0, centre.cycle),
            ("maze_north", side_.out_dy < 0, side_.cycle),
        ):
            v, cyc = np.asarray(v, bool), np.asarray(cyc)
            row = dict(exp_id=e, animal=animal[e], share=name, n=len(v), k=int(v.sum()))
            for lab, m in (("odd", cyc % 2 == 1), ("even", cyc % 2 == 0)):
                row |= {f"n_{lab}": int(m.sum()), f"k_{lab}": int(v[m].sum())}
            rows.append(row)
    shares = pd.DataFrame(rows)
    shares.to_csv(OUT / "choices-shares.csv", index=False)
    rng = np.random.default_rng(42)
    # left and right at the centre are left out: in a maze without loops a mouse that crossed
    # the centre has to cross it back, so these choices are not independent draws
    for name, g in shares[shares.share != "maze_west"].groupby("share", sort=False):
        k, n = g.k.to_numpy(), g.n.to_numpy()
        p0 = k.sum() / n.sum()

        def spread(k, n=n, p0=p0):
            return ((k - n * p0) ** 2 / (n * p0 * (1 - p0))).sum(axis=-1)

        null = spread(rng.binomial(n, p0, (10000, len(n))))
        a, b = (g[f"k_{h}"] / g[f"n_{h}"].where(g[f"n_{h}"] >= MIN_RATE) for h in ("odd", "even"))
        ok = (a.notna() & b.notna()).to_numpy()
        a, b = a[ok].to_numpy(), b[ok].to_numpy()
        rho = ss.spearman(a, b)
        mixed = [ss.spearman(a, rng.permutation(b)) for _ in range(2000)]
        tests.append(dict(measure=f"share {name}", contrast="spread over recordings",
                          est=spread(k) / (len(n) - 1), lo=(k / n).min(), hi=(k / n).max(),
                          p=(1 + (null >= spread(k)).sum()) / 10001, n_cells=len(n),
                          n_mice=g.animal.nunique()))  # fmt: skip
        tests.append(dict(measure=f"share {name}", contrast="odd against even cycles", est=rho,
                          p=(1 + np.sum(np.abs(mixed) >= abs(rho))) / 2001, n_cells=len(a),
                          n_mice=g.animal[ok].nunique()))  # fmt: skip
    pd.DataFrame(tests).to_csv(OUT / "choices-tests.csv", index=False)

    print("median bits per choice:", wide["all"].median().round(3).to_dict())
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(pd.DataFrame(tests).round(4).to_string())
    print({g: sorted({float(score[e][f"ridge {g}"][0]) for e in data}) for g in sets})


if __name__ == "__main__":
    main()
