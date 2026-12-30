"""Neighbours through a wall: the headline table, and the per-signal files joined.

Recomputes the headline measures of ``summarise.py`` for cell bodies and control ROIs (signal as it
is, all light) with 10,000 resamples of the two-level bootstrap, summarises the population
measures over mice, and writes under results/main-findings/neighbours/:

``table.csv`` / ``table.md``  measure x signal, cells next to control ROIs.
``summary_cells.csv``, ``population.csv``, ``per_mouse.csv``  the per-signal files of
    ``summarise.py`` joined.
``population_mice.csv``  population measures averaged per mouse, then over mice: median, interval
    of a bootstrap over mice, number of mice above zero.

Usage: PYTHONPATH=src python scripts/main_findings/neighbours/table.py [n_boot | join]
(``join`` only joins the per-signal files and summarises the population measures over mice.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarise import OUT, SIGNALS, cell_measures, load, roi_table  # noqa: E402

SEED = 20261230
HEAD = {
    "rel": "Map over the 23 squares: split-half Spearman correlation per ROI",
    "S_path1": "Similarity, path neighbours (E 1, P 1)",
    "S_wall": "Similarity, wall neighbours (E 1, P 7)",
    "S_path1-wall": "Path neighbours minus wall neighbours",
    "S_wall-de_perp_far": "Wall neighbours minus the same dead end with far dead ends (P 7, E 3-5)",
    "S_de_sib-de_gap": "Dead ends E 2 apart: joined by a junction (P 2) minus facing across a gap (P 10)",
    "S_de_near-de_opp_far": "Dead ends reached by opposite turns: near (E 2) minus far (E 4-6)",
    "S_type_same-type_diff": "Same kind of square minus different kind (not neighbours)",
    "S_de_same-de_opp_far": "Far dead ends: reached by the same turn minus by opposite turns",
    "S_de_turn_only-de_head_only": "Far dead ends: same turn, opposite heading minus same heading, opposite turn",
    "turn_rel": "Left-turn minus right-turn dead ends: split-half Spearman over ROIs",
}
POP = {
    "prho_graph_sametype": "Population, same kind of square: partial Spearman, dissimilarity with path given Euclidean",
    "prho_euclid_sametype": "Population, same kind of square: partial Spearman, dissimilarity with Euclidean given path",
}
POP_STATS = (
    "prho_graph",
    "prho_euclid",
    "graph_minus_euclid",
    "prho_graph_nt",
    "prho_euclid_nt",
    "prho_graph_local",
    "prho_graph_sametype",
    "prho_euclid_sametype",
    "D_path1-wall",
    "D_wall-de_perp_far",
    "D_de_sib-de_gap",
    "D_de_near-de_opp_far",
    "D_de_same-de_opp_far",
    "D_de_turn_only-de_head_only",
    "D_type_same-type_diff",
)


def over_mice(pop: pd.DataFrame, n_boot: int = 10000) -> pd.DataFrame:
    """Per-mouse means of the population measures, summarised over mice."""
    rng = np.random.default_rng(SEED)
    rows = []
    for key, g in pop.groupby(["signal", "variant", "cond", "group"]):
        for s in POP_STATS:
            for suffix in ("", "_z", "_null"):
                c = s + suffix
                if c not in g:
                    continue
                m = g.dropna(subset=[c]).groupby("animal")[c].mean().to_numpy()
                if m.size < 3:
                    continue
                boot = np.median(m[rng.integers(0, m.size, size=(n_boot, m.size))], axis=1)
                rows.append(
                    dict(
                        zip(("signal", "variant", "cond", "group"), key, strict=True),
                        stat=c,
                        median=float(np.median(m)),
                        mean=float(m.mean()),
                        lo=float(np.quantile(boot, 0.025)),
                        hi=float(np.quantile(boot, 0.975)),
                        n_mice=int(m.size),
                        n_pos=int((m > 0).sum()),
                    )
                )
    return pd.DataFrame(rows)


def main() -> None:
    join_only = len(sys.argv) > 1 and sys.argv[1] == "join"
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 and not join_only else 10000
    have = [s for s in SIGNALS if (OUT / f"summary_cells_{s}.csv").exists()]
    for stem in ("summary_cells", "population", "per_mouse"):
        pd.concat(
            [pd.read_csv(OUT / f"{stem}_{s}.csv", dtype={"animal": str}) for s in have]
        ).to_csv(OUT / f"{stem}.csv", index=False)
    pop = pd.read_csv(OUT / "population.csv", dtype={"animal": str})
    pm = over_mice(pop)
    pm.to_csv(OUT / "population_mice.csv", index=False)
    if join_only:
        return

    rows = []
    for signal in have:
        t = roi_table(load(signal), "raw", "all")
        res = {
            g: {
                r["measure"]: r
                for r in cell_measures(t[t["group"] == g], n_boot, only=tuple(HEAD))
            }
            for g in ("soma", "ctrl")
        }
        for m, label in HEAD.items():
            c, k = res["soma"].get(m), res["ctrl"].get(m)
            if c is None or k is None:
                continue
            rows.append(
                {
                    "measure": label,
                    "signal": signal,
                    "cells": c["est"],
                    "cells_lo": c["lo"],
                    "cells_hi": c["hi"],
                    "n_cells": c["n_cells"],
                    "n_mice": c["n_mice"],
                    "mice_same_way": f"{c['n_mice_same']}/{c['n_mice_value']}",
                    "control": k["est"],
                    "control_lo": k["lo"],
                    "control_hi": k["hi"],
                    "n_control": k["n_cells"],
                    "n_control_mice": k["n_mice"],
                    "control_mice_same_way": f"{k['n_mice_same']}/{k['n_mice_value']}",
                }
            )
        for m, label in POP.items():
            x = pm[
                (pm.signal == signal) & (pm.variant == "raw") & (pm.cond == "all") & (pm.stat == m)
            ].set_index("group")
            if "soma" not in x.index or "ctrl" not in x.index:
                continue
            c, k = x.loc["soma"], x.loc["ctrl"]
            n_soma = int(
                pop[
                    (pop.signal == signal)
                    & (pop.variant == "raw")
                    & (pop.cond == "all")
                    & (pop.group == "soma")
                ]["n_roi"].sum()
            )
            n_ctrl = int(
                pop[
                    (pop.signal == signal)
                    & (pop.variant == "raw")
                    & (pop.cond == "all")
                    & (pop.group == "ctrl")
                ]["n_roi"].sum()
            )
            rows.append(
                {
                    "measure": label + " (median over mice)",
                    "signal": signal,
                    "cells": c["median"],
                    "cells_lo": c["lo"],
                    "cells_hi": c["hi"],
                    "n_cells": n_soma,
                    "n_mice": int(c["n_mice"]),
                    "mice_same_way": f"{int(c['n_pos']) if c['median'] > 0 else int(c['n_mice'] - c['n_pos'])}/{int(c['n_mice'])}",
                    "control": k["median"],
                    "control_lo": k["lo"],
                    "control_hi": k["hi"],
                    "n_control": n_ctrl,
                    "n_control_mice": int(k["n_mice"]),
                    "control_mice_same_way": f"{int(k['n_pos']) if k['median'] > 0 else int(k['n_mice'] - k['n_pos'])}/{int(k['n_mice'])}",
                }
            )
        print(signal, "done", flush=True)
    tab = pd.DataFrame(rows)
    order = {
        lab: i
        for i, lab in enumerate(
            list(HEAD.values()) + [v + " (median over mice)" for v in POP.values()]
        )
    }
    tab = tab.sort_values(
        by=["measure", "signal"],
        key=lambda s: (
            s.map(order) if s.name == "measure" else s.map({k: i for i, k in enumerate(SIGNALS)})
        ),
    )
    tab.to_csv(OUT / "table.csv", index=False)
    lines = [
        "| Measure | ROIs (n / mice) | " + " | ".join(have) + " |",
        "| --- | --- | " + " | ".join("---" for _ in have) + " |",
    ]
    for label in order:
        x = tab[tab.measure == label].set_index("signal")
        if x.empty:
            continue
        first = x.iloc[0]
        cells = [
            f"{x.loc[s].cells:+.2f} [{x.loc[s].cells_lo:+.2f}, {x.loc[s].cells_hi:+.2f}] {x.loc[s].mice_same_way}"
            if s in x.index
            else ""
            for s in have
        ]
        ctrl = [
            f"{x.loc[s].control:+.2f} [{x.loc[s].control_lo:+.2f}, {x.loc[s].control_hi:+.2f}] {x.loc[s].control_mice_same_way}"
            if s in x.index
            else ""
            for s in have
        ]
        lines.append(
            f"| {label} | cells {first.n_cells} / {first.n_mice} | " + " | ".join(cells) + " |"
        )
        lines.append(
            f"| | control {first.n_control} / {first.n_control_mice} | " + " | ".join(ctrl) + " |"
        )
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
