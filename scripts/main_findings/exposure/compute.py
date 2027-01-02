"""Exploration of the maze over the recordings of a mouse, within a recording, and by cell type.

A description, not a test of an effect of exposure: five mice were recorded more than once.

Recordings: the 23 used for imaging and the two left out for imaging quality alone; not
20221117_13_20_31_1118317, in which the mouse stayed on one side of the maze. 25 recordings of
15 mice. The order of the recordings of a mouse is that of their dates
(hm2p.qc.behaviour.exposure_order); it is the exposure number only where KNOWN_FIRST says so.

Measures, from the route through the maze (hm2p.maze.route, peeks removed) in the first 25 min
of the recording; time is minutes of route, which leaves out frames marked as bad behaviour:

squares                squares visited, of 23
min_to_half, min_to_90 minutes of route until 12 and 21 squares had been entered; censored at
                       the minutes of route in the window when not reached
moves_per_min          moves between squares per minute
dead_entries_per_min   entries of a dead end per minute
return_share           share of entries of a dead end followed by another entry of the same
                       dead end within 60 s of leaving it
repeat_share           share of entries of a dead end that are into the dead end entered before
                       (no other dead end between); unlike return_share it does not depend on
                       how fast the mouse moves
directness             shortest path between two dead ends visited one after the other divided
                       by the moves made between them, summed over the pairs
back_share             share of junction passes that leave by the arm they came in by
choice_entropy         entropy of the arm out given the junction and the arm in
junction_entropy       entropy of the arm out given the junction (the transitions at the
                       junction squares; elsewhere the maze fixes the transition)

The two entropies are computed in the same number of passes for every recording, drawn without
replacement, because the estimate falls with the number of passes. Each has beside it the value
of a random walk on the maze graph at the same passes (exposure_stats.equalised_entropy). The
description of a session as a sequence of maze nodes, and the entropy of the turning decision
at a junction, follow Rosenberg et al. 2021. "Mice in a labyrinth show rapid learning, sudden
insight, and efficient exploration." eLife 10:e66175. doi:10.7554/eLife.66175 (PMID 34196271).
Code: https://github.com/markusmeister/Rosenberg-2021-Repository

The same measures for the first and the last third of each recording (thirds as in
behaviour.json; entropies at the smaller number of passes of the two thirds) give the change
within a recording: mean over recordings of last minus first third, with mice and then
recordings resampled (cell_level.cell_test). A share of fewer than 5 entries, pairs or passes
is not given.

Reads   results/main-findings/behaviour/behaviour.json (behaviour/compute.py) and
        metadata/imaging/experiments.csv.
Writes  results/main-findings/exposure/: recordings.csv (one row per recording), junctions.csv
        (choices per recording and junction), courses.csv (the five mice recorded more than
        once), courses.png, summary.json. Prints the tables. Local files only.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))

import cell_level  # noqa: E402
import exposure_stats as es  # noqa: E402
import mouse_level  # noqa: E402

from hm2p.maze.junctions import CHOICES, junction_arms  # noqa: E402
from hm2p.maze.route_measures import MIN_PASSES_FOR_ENTROPY  # noqa: E402
from hm2p.maze.topology import build_rose_maze  # noqa: E402
from hm2p.qc.behaviour import exposure_order  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "exposure"
WINDOW_S = 25 * 60.0
RETURN_S = 60.0
N_DRAWS = 200
MIN_EVENTS = 5  # a share of fewer entries, pairs or passes is not given
LEFT_OUT = ("20221117_13_20_31_1118317",)
# recordings known to be the first time the mouse was in the maze (Tristan, 2027-01-01; the
# sheet has the "1" of 1117217 on the recording of 1 June, its first exposure was 31 May)
KNOWN_FIRST = (
    "20211216_14_36_39_1115816",
    "20220408_15_01_57_1116663",
    "20221004_10_42_58_1118023",
    "20220531_11_06_13_1117217",
    "20221115_13_27_42_1118213",
)
MAZE = build_rose_maze()
N_SQ = len(MAZE.cell_list)
DEAD = np.array([MAZE.node_types[c] == "dead_end" for c in MAZE.cell_list])
HALF, MOST = int(np.ceil(0.5 * N_SQ)), int(np.ceil(0.9 * N_SQ))
CENSORED = {"min_to_half": "half_censored", "min_to_90": "most_censored"}
LABEL = {
    "squares": "squares visited (of 23)",
    "min_to_half": f"min of route to {HALF} squares",
    "min_to_90": f"min of route to {MOST} squares",
    "moves_per_min": "moves between squares per min",
    "dead_entries_per_min": "dead-end entries per min",
    "return_share": "dead-end entries with a return in 60 s (share)",
    "repeat_share": "same dead end entered again (share)",
    "directness": "directness between dead ends",
    "back_share": "junction passes that go back (share)",
    "choice_entropy": "entropy of arm out | junction, arm in (bits)",
    "junction_entropy": "entropy of arm out | junction (bits)",
}
MEASURES = tuple(LABEL)
THIRD_MEASURES = tuple(m for m in MEASURES if m not in CENSORED)
COLOUR = {"penk": "#257de0", "nonpenk": "#f47230"}  # as on the main findings page
NAME = {"penk": "Penk+", "nonpenk": "Penk⁻CamKII+"}
MARKER = {"empty": "o", "periods given": "s", "?": "^"}
INK, INK2, GRID = "#191919", "#5e5e5e", "#e4e4e0"


def share(num: float, den: float, least: float = 0) -> float:
    """``num / den``; NaN when ``den`` is zero or below ``least``."""
    return float(num / den) if den and den >= least else float("nan")


def measures(s: dict, a: float, b: float) -> tuple[dict, pd.DataFrame]:
    """Measures of one recording in the window [a, b) s, and its junction passes in the window."""
    r = pd.DataFrame({k: s["route"][k] for k in ("square", "t_in", "t_out", "start", "filled")})
    r["move"] = r["start"] == 0
    w = es.window_route(r, a, b)
    sq = w["square"].to_numpy()
    minutes = float((w["t_out"] - w["t_in"]).sum() / 60.0)
    half, half_c = es.time_to_coverage(sq, w["entry_min"], HALF, minutes)
    most, most_c = es.time_to_coverage(sq, w["entry_min"], MOST, minutes)
    entered = w["entered"].to_numpy()
    n_ret, ret = es.dead_end_returns(sq, w["t_in"], w["t_out"], w["start"], DEAD, RETURN_S)
    n_pair, short, moved, n_rep = es.dead_end_pairs(sq, w["start"], DEAD, MAZE.dist)
    p = pd.DataFrame({k: s["passes"][k] for k in ("junction", "arm_in", "arm_out", "choice", "t")})
    p = p[(p["t"] >= a) & (p["t"] < b)]
    out = {
        "route_min": minutes,
        "squares": float(len(set(sq.tolist()))),
        "min_to_half": half,
        "half_censored": half_c,
        "min_to_90": most,
        "most_censored": most_c,
        "moves_per_min": share(int((w["move"] & entered).sum()), minutes),
        "dead_entries_per_min": share(
            int((DEAD[sq] & entered & (w["filled"] == 0)).sum()), minutes
        ),
        "return_n": n_ret,
        "return_share": share(ret, n_ret, MIN_EVENTS),
        "repeat_share": share(n_rep, n_pair + n_rep, MIN_EVENTS),
        "direct_n": n_pair,
        "directness": share(short, moved) if n_pair >= MIN_EVENTS else float("nan"),
        "passes": len(p),
        "back_share": share(int((p["choice"] == CHOICES.index("back")).sum()), len(p), MIN_EVENTS),
    }
    return out, p


def entropies(p: pd.DataFrame, n: int, seed: int) -> dict:
    """The two entropies of the junction passes ``p`` in ``n`` passes, with the random walk."""
    if n < MIN_PASSES_FOR_ENTROPY:
        n = 0
    junction, arm_out = p["junction"].to_numpy(), p["arm_out"].to_numpy()
    with_arm_in = junction * 100 + p["arm_in"].to_numpy()
    c, cw = es.equalised_entropy(with_arm_in, arm_out, n, n_draws=N_DRAWS, seed=seed)
    j, jw = es.equalised_entropy(junction, arm_out, n, n_draws=N_DRAWS, seed=seed)
    return {
        "entropy_passes": n,
        "choice_entropy": c,
        "choice_entropy_walk": cw,
        "junction_entropy": j,
        "junction_entropy_walk": jw,
    }


def sheet_marks(row: dict, bad: list, exp_id: str, rank: int) -> dict:
    """What the sheet says about exposure and about the tether, for one recording."""
    times = row["bad_behav_times"].strip()
    num = row["maze_session_num"].strip()
    if exp_id in KNOWN_FIRST:
        exposure = "first"
    elif rank > 1 or (num.isdigit() and int(num) > 1):
        exposure = "later"
    else:
        exposure = "not known"
    notes = [x.strip() for x in row["Notes"].split(".") if "tether" in x.lower()]
    bad_s = sum(max(0.0, min(b, WINDOW_S) - min(a, WINDOW_S)) for a, b in bad)
    return {
        "exposure": exposure,
        "sheet_maze_session_num": num,
        "bad_times": "?" if times == "?" else ("periods given" if times else "empty"),
        "bad_min": round(bad_s / 60.0, 2),
        "tether_note": ". ".join(notes),
    }


def junction_rows(p: pd.DataFrame) -> list[dict]:
    """Choices at each junction in the passes ``p``."""
    arms = {MAZE.cell_to_idx[j]: a for j, a in junction_arms(MAZE).items()}
    rows = []
    for j, g in p.groupby("junction"):
        counts = np.bincount(g["choice"], minlength=len(CHOICES))
        enough = len(g) >= MIN_PASSES_FOR_ENTROPY
        rows.append(
            {
                "junction": int(j),
                "col": MAZE.cell_list[j][0],
                "row": MAZE.cell_list[j][1],
                "role": arms[j].role,
                "passes": len(g),
                **{c: int(k) for c, k in zip(CHOICES, counts, strict=True)},
                "entropy_given_arm_in": es.conditional_entropy_bits(g["arm_in"], g["arm_out"])
                if enough
                else float("nan"),
            }
        )
    return rows


def courses(rec: pd.DataFrame) -> pd.DataFrame:
    """First against last recording of every mouse recorded more than once, per measure."""
    rows = []
    for animal, g in rec[rec["n_recordings"] > 1].groupby("animal"):
        g = g.sort_values("date_rank")
        for m in MEASURES:
            v = g[m].to_numpy(dtype=float)
            cens = g[CENSORED[m]].to_numpy() if m in CENSORED else np.zeros(len(g), dtype=bool)
            if m in CENSORED:
                sign = es.censored_change(v[0], v[-1], bool(cens[0]), bool(cens[-1]))
            else:
                sign = float(np.sign(v[-1] - v[0]))
            rows.append(
                {
                    "animal": animal,
                    "celltype": g["celltype"].iloc[0],
                    "measure": m,
                    "days": "; ".join(f"{d:g}" for d in g["days_since_first"]),
                    "values": "; ".join(
                        f"{'>' if c else ''}{x:.3g}" for x, c in zip(v, cens, strict=True)
                    ),
                    "first": v[0],
                    "last": v[-1],
                    "change": v[-1] - v[0],
                    "direction": sign,
                    "first_is_first_exposure": g["exposure"].iloc[0] == "first",
                    "bad_times": "; ".join(g["bad_times"]),
                }
            )
    return pd.DataFrame(rows)


def within(rec: pd.DataFrame) -> pd.DataFrame:
    """Last third minus first third of a recording, over recordings, per measure."""
    rows = []
    for m in THIRD_MEASURES:
        d = (rec[f"{m}_t3"] - rec[f"{m}_t1"]).to_numpy(dtype=float)
        ok = np.isfinite(d)
        animals = rec["animal"].to_numpy()[ok]
        per_mouse = pd.Series(d[ok]).groupby(animals).mean()
        firsts = rec.loc[ok].groupby("animal")[f"{m}_t1"].mean()
        lasts = rec.loc[ok].groupby("animal")[f"{m}_t3"].mean()
        if len(per_mouse) >= 2:
            t = cell_level.cell_test(d[ok], animals, statistic=np.mean)
        else:
            t = dict.fromkeys(("est", "lo", "hi", "p"), float("nan"))
        rows.append(
            {
                "measure": m,
                "first_third": firsts.median(),
                "last_third": lasts.median(),
                "change": t["est"],
                "lo": t["lo"],
                "hi": t["hi"],
                "p": t["p"],
                "mice_up": int((per_mouse > 0).sum()),
                "mice_down": int((per_mouse < 0).sum()),
                "n_mice": len(per_mouse),
                "n_recordings": int(ok.sum()),
            }
        )
    return pd.DataFrame(rows)


def genotypes(first: pd.DataFrame) -> pd.DataFrame:
    """Penk-negative CamKII+ against Penk+ mice at the first recording, per measure."""
    rows = []
    for m in MEASURES:
        v = first[m].to_numpy(dtype=float).copy()
        cens = first[CENSORED[m]].to_numpy(dtype=bool) if m in CENSORED else np.zeros(len(v), bool)
        v[cens] = WINDOW_S / 60.0  # not reached: ranked above every time that was reached
        kind = first["celltype"].to_numpy()
        t = mouse_level.stratified_permutation(v, kind, ["all"] * len(v), "nonpenk")
        row = {"measure": m}
        for k in ("penk", "nonpenk"):
            x = v[(kind == k) & np.isfinite(v)]
            row.update(
                {
                    f"{k}_median": float(np.median(x)) if x.size else float("nan"),
                    f"{k}_min": float(x.min()) if x.size else float("nan"),
                    f"{k}_max": float(x.max()) if x.size else float("nan"),
                    f"{k}_n": int(x.size),
                }
            )
        row.update(delta=t["delta"], p=t["p"], n_censored=int(cens.sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def plot(rec: pd.DataFrame, path: Path) -> None:
    """Every measure against the order of recording, one line per mouse."""
    fig, axes = plt.subplots(3, 4, figsize=(15, 10.5))
    mice = sorted(rec["animal"].unique())
    shift = dict(zip(mice, np.linspace(-0.22, 0.22, len(mice)), strict=True))
    for ax, m in zip(axes.ravel(), MEASURES, strict=False):
        if f"{m}_walk" in rec:
            ax.axhline(rec[f"{m}_walk"].mean(), color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.annotate(
                "random walk",
                (4.3, rec[f"{m}_walk"].mean()),
                ha="right",
                va="bottom",
                fontsize=8,
                color=INK2,
            )
        for animal, g in rec.groupby("animal"):
            g = g.sort_values("date_rank")
            x = g["date_rank"].to_numpy() + shift[animal]
            y = g[m].to_numpy(dtype=float)
            colour = COLOUR[g["celltype"].iloc[0]]
            ax.plot(x, y, color=colour, lw=1.6, alpha=0.75, zorder=2)
            for xi, yi, (_, r) in zip(x, y, g.iterrows(), strict=True):
                ax.plot(
                    xi,
                    yi,
                    MARKER[r["bad_times"]],
                    ms=8,
                    color=colour,
                    mec=INK if r["exposure"] == "first" else "white",
                    mew=1.6 if r["exposure"] == "first" else 1.0,
                    zorder=3,
                )
                if r["tether_note"]:
                    ax.annotate(
                        "t", (xi, yi), (5, -9), textcoords="offset points", fontsize=8, color=INK2
                    )
                if m in CENSORED and r[CENSORED[m]]:
                    ax.annotate(
                        "↑", (xi, yi), (-3, 6), textcoords="offset points", fontsize=10, color=INK
                    )
        ax.set_title(LABEL[m], fontsize=9.5, color=INK, loc="left")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.6, 4.4)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[-1, -1].axis("off")
    for ax in axes.ravel()[len(MEASURES) - 4 : len(MEASURES)]:
        ax.set_xlabel("order of recording of the mouse", fontsize=9, color=INK2)
    handles = [
        Line2D([], [], color=COLOUR[k], marker="o", ms=8, mec="white", lw=1.6, label=NAME[k])
        for k in COLOUR
    ]
    handles += [
        Line2D([], [], color=INK2, marker=MARKER[k], ms=8, mec="white", lw=0, label=label)
        for k, label in (
            ("empty", "bad_behav_times empty"),
            ("periods given", "periods given"),
            ("?", '"?": periods held by the tether not marked'),
        )
    ]
    handles += [
        Line2D(
            [],
            [],
            color="white",
            marker="o",
            ms=8,
            mec=INK,
            mew=1.6,
            lw=0,
            label="known first exposure",
        ),
        Line2D(
            [],
            [],
            color=INK2,
            marker="$t$",
            ms=7,
            lw=0,
            label="sheet notes restriction by the tether",
        ),
        Line2D(
            [],
            [],
            color=INK,
            marker=r"$\uparrow$",
            ms=8,
            lw=0,
            label="not reached in the 25 min (censored)",
        ),
    ]
    axes[-1, -1].legend(handles=handles, loc="center", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(
        "Exploration of the maze in the first 25 min of each recording, by order of recording "
        f"({rec['animal'].nunique()} mice, {len(rec)} recordings; description, no test)",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def records(df: pd.DataFrame) -> list[dict]:
    """Rows of a table as dicts with NaN as None, for JSON."""
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with open(ROOT / "results" / "main-findings" / "behaviour" / "behaviour.json") as f:
        beh = json.load(f)
    if [tuple(c) for c in beh["layout"]["cells"]] != MAZE.cell_list:
        raise SystemExit("the squares of behaviour.json are not those of the maze graph")
    with open(ROOT / "metadata" / "imaging" / "experiments.csv", newline="") as f:
        sheet = {r["exp_id"]: r for r in csv.DictReader(f)}
    entries = [e for e in beh["entries"] if e["exp_id"] not in LEFT_OUT]
    order = exposure_order([e["exp_id"] for e in entries])

    rows, in_window, in_thirds, junctions, check = [], {}, {}, [], []
    for e in entries:
        x, s = e["exp_id"], e["summary"]
        total = s["n_frames"] / s["fps"]
        m, in_window[x] = measures(s, 0.0, WINDOW_S)
        t1, p1 = measures(s, 0.0, total / 3)
        t3, p3 = measures(s, 2 * total / 3, total + 1.0)
        in_thirds[x] = (p1, p3)
        row = {
            "exp_id": x,
            "animal": e["animal"],
            "celltype": e["celltype"],
            **order[x],
            **sheet_marks(sheet[x], s["bad"], x, order[x]["date_rank"]),
            "excluded_for_imaging": int(e["exclude"]),
            "duration_min": round(total / 60.0, 2),
            **m,
            **{
                f"{k}_t1": v
                for k, v in t1.items()
                if k in (*THIRD_MEASURES, "route_min", "passes")
            },
            **{
                f"{k}_t3": v
                for k, v in t3.items()
                if k in (*THIRD_MEASURES, "route_min", "passes")
            },
        }
        rows.append(row)
        junctions += [
            {"exp_id": x, "animal": e["animal"], "bad_times": row["bad_times"], **j}
            for j in junction_rows(in_window[x])
        ]
        # the thirds against the values of behaviour.json, which were computed at camera rate
        for block, mine in (("third1", t1), ("third3", t3)):
            theirs = s["blocks"][block]["measures"]
            for a, b in (
                ("route_min", "route_min"),
                ("moves_per_min", "moves_per_min"),
                ("dead_entries_per_min", "dead_end_entries_per_min"),
                ("passes", "passes"),
                ("back_share", "back_share"),
            ):
                if theirs[b] is not None and np.isfinite(mine[a]):
                    check.append(
                        {"measure": a, "diff": abs(mine[a] - theirs[b]), "value": theirs[b]}
                    )

    n_passes = min(
        (len(p) for p in in_window.values() if len(p) >= MIN_PASSES_FOR_ENTROPY), default=0
    )
    for i, row in enumerate(rows):
        x = row["exp_id"]
        row.update(entropies(in_window[x], n_passes if len(in_window[x]) >= n_passes else 0, i))
        p1, p3 = in_thirds[x]
        n = min(len(p1), len(p3))
        for tag, p in (("t1", p1), ("t3", p3)):
            row.update({f"{k}_{tag}": v for k, v in entropies(p, n, i).items()})

    rec = pd.DataFrame(rows).sort_values(["animal", "date_rank"]).reset_index(drop=True)
    rec.insert(5, "n_recordings", rec.groupby("animal")["exp_id"].transform("size"))
    first = rec[rec["date_rank"] == 1]
    cour, with_, geno = courses(rec), within(rec), genotypes(first)
    direction = (
        cour.groupby("measure", sort=False)
        .agg(
            up=("direction", lambda d: int((d > 0).sum())),
            down=("direction", lambda d: int((d < 0).sum())),
            same_or_open=("direction", lambda d: int((~np.isfinite(d) | (d == 0)).sum())),
            median_change=("change", "median"),
        )
        .reset_index()
    )
    chk = (
        pd.DataFrame(check)
        .groupby("measure")
        .agg(max_diff=("diff", "max"), median_value=("value", "median"))
    )

    rec.to_csv(OUT / "recordings.csv", index=False)
    pd.DataFrame(junctions).to_csv(OUT / "junctions.csv", index=False)
    cour.to_csv(OUT / "courses.csv", index=False)
    plot(rec, OUT / "courses.png")
    summary = {
        "window_min": WINDOW_S / 60.0,
        "return_s": RETURN_S,
        "n_squares": N_SQ,
        "squares_for_half_and_90": [HALF, MOST],
        "min_events": MIN_EVENTS,
        "entropy_draws": N_DRAWS,
        "passes_per_entropy": n_passes,
        "n_recordings": len(rec),
        "n_mice": {k: int(v) for k, v in first["celltype"].value_counts().items()},
        "mice_recorded_more_than_once": sorted(cour["animal"].unique().tolist()),
        "first_recording_exposure": {
            k: int(v) for k, v in first["exposure"].value_counts().items()
        },
        "bad_times": {k: int(v) for k, v in rec["bad_times"].value_counts().items()},
        "thirds_against_behaviour_json": records(chk.reset_index()),
        "first_against_last_recording": records(direction),
        "within_recording": records(with_),
        "celltype_first_recording": records(geno),
        "known_first_exposure": records(rec[rec["exposure"] == "first"]),
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
    marks = [
        "exp_id",
        "celltype",
        "date_rank",
        "days_since_first",
        "exposure",
        "bad_times",
        "bad_min",
    ]
    print(f"{len(rec)} recordings of {rec['animal'].nunique()} mice; {summary['n_mice']}")
    print(f"passes per entropy estimate, first 25 min: {n_passes}\n")
    print(rec[[*marks, "route_min", "passes", *MEASURES]].to_string(index=False), "\n")
    print("tether notes of the sheet")
    print(
        rec.loc[rec["tether_note"] != "", ["exp_id", "tether_note"]].to_string(index=False), "\n"
    )
    print(
        "censored:",
        rec.loc[
            rec["half_censored"] | rec["most_censored"], ["exp_id", *CENSORED, *CENSORED.values()]
        ].to_string(index=False),
        "\n",
    )
    print("first against last recording, mice recorded more than once")
    print(
        cour[["animal", "celltype", "measure", "days", "values", "change", "direction"]].to_string(
            index=False
        )
    )
    print(direction.to_string(index=False), "\n")
    print("last third minus first third of a recording (mice, then recordings resampled)")
    print(with_.to_string(index=False), "\n")
    print("first recording, Penk-negative CamKII+ against Penk+ (exact permutation over mice)")
    print(geno.to_string(index=False), "\n")
    print("known first exposure")
    print(
        rec.loc[
            rec["exposure"] == "first", ["animal", "celltype", "bad_times", *MEASURES]
        ].to_string(index=False),
        "\n",
    )
    print("thirds against behaviour.json (largest difference)")
    print(chk.to_string())


if __name__ == "__main__":
    main()
