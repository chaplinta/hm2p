"""Calcium transients of the putative soma-dendrite pairs: in both, in the soma alone or in the
dendrite alone, and whether the transients seen in one of the two alone have the tuning of the
joint ones.

Reads ``pairs.csv`` of pairs.py. A dendrite ROI is given to the soma with whose transients the
largest share of its own are paired (``frac_dend``), among the somas that meet
``somadend_stats.passes``: 10 transients or more in each ROI, at least half of the transients of
the dendrite paired with one of the soma, and no jittered surrogate with as many coincidences.
The share of the soma's transients that are paired is not a criterion (see ``passes``).

**Classes of transients.** For each putative pair the onsets are paired one to one within
WINDOW_S. A transient without a partner is not taken as absent from the other ROI at once: the
other trace is measured around its onset (``somadend_stats.response_sd``). A rise of
RESPONSE_SD noise SDs or more is a transient below the detection threshold of 5 SDs
(``soma_sub``: seen in the soma, below threshold in the dendrite; ``dend_sub`` the reverse).
Only transients without such a rise are ``soma_only`` or ``dend_only``. ``ctrl_soma`` and
``ctrl_dend`` give the share of 500 random frames at which the trace rises that far.

**Choice and measurement on separate data.** Choosing pairs by their share of joint transients
and then reporting that share is circular. The pairs are therefore also chosen from alternate
light cycles alone (columns ``..._h0`` and ``..._h1`` of ``pairs.csv``, 5 transients or more per
ROI) and their transients counted in the other cycles.

**Tuning.** Among the transients of the dendrite that start while the mouse moves (2.5 cm/s or
more), those of class ``dend_only`` are compared with the joint ones when there are 15 of each
(``somadend_stats.MIN_CLASS_EVENTS``): head direction in N_HD sectors and place in the squares
of the maze (``somadend_stats.compare_classes``). The measure is the total variation distance
between the two histograms. Its p value is the share of 2,000 shuffles of the class labels among
those transients, within lights on and within lights off, that give a distance at least as
large. Both classes share the time the mouse spent in each sector, so a difference between the
histograms is a difference between the tuning curves. For head direction the difference of the
preferred directions is tested in the same shuffles, and the rank correlation of the two curves
is given as a description.

Putative pairs have few dendrite-only transients, so few can be tested one by one. The test is
therefore also made over all pairs with at least one dendrite-only and 15 joint transients
(``somadend_stats.pooled_permutation``): the distance of each pair, and for head direction how
far its dendrite-only transients lie at the preferred direction of its joint ones
(``somadend_stats.alignment``), are averaged over pairs with the number of dendrite-only
transients as weight, and set against the same average in each shuffle. As a measure of what
that test can detect it is repeated N_RANDOM times with the dendrite-only transients of every
pair put at random times of the same recording and state of the lights.

**Soma-only transients.** The same comparison is made per soma, over all the dendrites given to
it: a transient of the soma is joint when it is paired in at least one of them and soma only
when it is unpaired and without a rise in every one. Soma-only transients are the small ones,
so the comparison is repeated with the labels shuffled within thirds of transient size (columns
``size_...``; ``soma_only_vs_joint_size_held`` in the summary).

Outputs in results/main-findings/somadend: ``events.csv`` (one row per transient of each ROI of
each pair), ``pair-events.csv`` (one row per pair), ``soma-events.csv`` (one row per soma with a
dendrite), ``summary.json``; and ``results/main-findings/data/somadend.json``, the summary and
the chosen pairs for the main findings page. Over pairs, intervals come from the bootstrap over
mice and then pairs (``cell_level.cell_test``). Local files only.

Usage: PYTHONPATH=src python scripts/main_findings/somadend/events.py [workers]
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test  # noqa: E402
from pairs import OUT, SEED, F, read_events, recordings  # noqa: E402
from somadend_stats import (  # noqa: E402
    MIN_CLASS_EVENTS,
    MIN_EVENTS,
    N_PERM,
    RESPONSE_SD,
    WINDOW_S,
    compare_classes,
    event_classes,
    match_events,
    passes,
    pooled_permutation,
    response_sd,
    select_pairs,
)

SPEED_CM_S = 2.5
N_HD = 12  # sectors of 30 degrees
NX, NY = 7, 5  # squares of the maze
N_CONTROL = 500
N_RANDOM = 20  # draws of the control with the dendrite-only transients at random times
N_PERM_RANDOM = 500
CLASSES = ("joint", "soma_sub", "dend_sub", "soma_only", "dend_only")


def choose(pairs: pd.DataFrame, suffix: str = "", min_events: int = MIN_EVENTS) -> np.ndarray:
    """Rows of ``pairs.csv`` that are putative pairs, from the columns with ``suffix``."""
    ok = passes(
        pairs["n_soma" + suffix],
        pairs["n_dend" + suffix],
        pairs["frac_dend" + suffix],
        pairs["p" + suffix],
        min_events=min_events,
    )
    key = pairs.exp_id + ":" + pairs.dend.astype(str)
    return select_pairs(key, pairs["frac_dend" + suffix], ok)


def one(
    args: tuple[int, dict, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], pd.DataFrame]:
    number, rec, sub = args
    with h5py.File(F / "sync" / rec["rel"] / "sync.h5") as h:
        ev = read_events(h)
        fps = float(h.attrs["fps_imaging"])
        bad = h["bad_frames"][:].astype(bool)
        light = h["light_on"][:].astype(bool)
        speed = h["speed_cm_s"][:].astype(float)
        hd = h["hd_deg"][:].astype(float)
        x, y = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
        rois = np.unique(np.r_[sub.soma.to_numpy(), sub.dend.to_numpy()])
        dff = dict(zip(rois.tolist(), h["dff"][rois].astype(float), strict=True))
        noise = h["transients_roi/noise_sd"][:].astype(float)
    with np.errstate(invalid="ignore"):
        moving = (speed >= SPEED_CM_S) & ~bad
    hd_ok = moving & np.isfinite(hd)
    place_ok = moving & np.isfinite(x) & np.isfinite(y)
    hd_bin = np.clip(np.nan_to_num(np.floor((hd % 360.0) * N_HD / 360.0)), 0, N_HD - 1).astype(int)
    place_bin = (
        np.clip(np.nan_to_num(np.floor(y)), 0, NY - 1) * NX
        + np.clip(np.nan_to_num(np.floor(x)), 0, NX - 1)
    ).astype(int)
    occupancy_hd = np.bincount(hd_bin[hd_ok], minlength=N_HD) / fps
    pool = {  # frames a transient could have come at, by the state of the lights
        (kind, lit): np.flatnonzero(ok & (light == lit))
        for kind, ok in (("hd", hd_ok), ("place", place_ok))
        for lit in (True, False)
    }
    by_roi = {int(r): g for r, g in ev.groupby("roi")}
    rng = np.random.default_rng(SEED + 1000 + number)
    control = rng.choice(np.flatnonzero(~bad), N_CONTROL)
    events, rows, shuffles = [], [], []
    kinds = (
        ("hd", hd_ok, hd_bin, N_HD, occupancy_hd),
        ("place", place_ok, place_bin, NX * NY, None),
    )

    def tuning(row: dict, key: dict, unit: str, fr, only, size=None, prefix: str = "") -> None:
        """Compare the transients ``only`` with the others of one ROI for head direction and
        place. Fills ``row`` and adds the values of every shuffle to ``shuffles``. With
        ``size`` (a class of transient size per transient) the labels are also shuffled within
        each size class."""
        for kind, ok, bins, n_bins, occ in kinds:
            m = ok[fr]
            at, is_only, lit = bins[fr[m]], only[m], light[fr[m]]
            strata = lit.astype(int) if size is None else lit.astype(int) + 2 * size[m]
            for draw in range(-1, N_RANDOM):  # -1: the data
                where = at
                if draw >= 0:  # control: the transients of class ``only`` put at random times
                    where = at.copy()
                    where[is_only] = [bins[rng.choice(pool[kind, bool(q)])] for q in lit[is_only]]
                res = compare_classes(
                    where,
                    is_only,
                    n_bins,
                    strata,
                    rng,
                    occ,
                    n_perm=N_PERM if draw < 0 else N_PERM_RANDOM,
                    min_a=1,
                    keep_shuffles=True,
                )
                if not res:
                    break
                # the values of every shuffle, for the test pooled over ROIs
                kept = {k: res.pop(k) for k in ("tv_shuffles", "align_shuffles") if k in res}
                value = dict(n=res["n_a"], tv=res["tv"], align=res.get("align"))
                shuffles.append(dict(key, unit=unit, kind=kind, draw=draw, **value, **kept))
                if draw < 0:
                    for k, v in res.items():  # class a is the "only" class, class b joint
                        k = k.replace("_a", "_only").replace("_b", "_joint")
                        row[f"{prefix}{kind}_{k}"] = v

    soma_classes: dict[int, list[np.ndarray]] = {}
    for pair in sub.itertuples():
        s, d = int(pair.soma), int(pair.dend)
        es, ed = by_roi[s].copy(), by_roi[d].copy()
        ia, ib = match_events(es.onset_time.to_numpy(), ed.onset_time.to_numpy(), WINDOW_S)
        for own, other, idx, source in ((es, d, ia, "soma"), (ed, s, ib, "dend")):
            joint = np.zeros(len(own), dtype=bool)
            joint[idx] = True
            own["partner_sd"] = response_sd(dff[other], noise[other], own.frame.to_numpy(), fps)
            own["cls"] = event_classes(joint, own.partner_sd.to_numpy(), source)
            own["source"] = source
            own["amp_sd"] = own.amplitude / noise[s if source == "soma" else d]
        row_key = dict(exp_id=rec["exp_id"], animal=rec["animal"], soma=s, dend=d)
        row = dict(row_key)
        # a joint transient is counted once, from the soma
        cls = np.r_[es.cls.to_numpy(), ed.cls.to_numpy()[ed.cls.to_numpy() != "joint"]]
        half = np.r_[es.half.to_numpy(), ed.half.to_numpy()[ed.cls.to_numpy() != "joint"]]
        for c in (*CLASSES, "unknown"):
            row["ev_" + c] = int((cls == c).sum())
            for k in (0, 1):
                row[f"ev_{c}_h{k}"] = int(((cls == c) & (half == k)).sum())
        for name, roi in (("soma", s), ("dend", d)):
            rise = response_sd(dff[roi], noise[roi], control, fps)
            row["ctrl_" + name] = float((rise[np.isfinite(rise)] >= RESPONSE_SD).mean())
        for c in ("dend_only", "joint"):
            row[f"amp_sd_{c}"] = float(ed.amp_sd[ed.cls == c].median())
        use = ed[ed.cls.isin(["dend_only", "joint"])]
        tuning(row, row_key, "dend", use.frame.to_numpy(), (use.cls == "dend_only").to_numpy())
        if pair.sel:
            soma_classes.setdefault(s, []).append(es.cls.to_numpy())
        rows.append(row)
        both = pd.concat([es, ed])
        fr = both.frame.to_numpy()
        events.append(
            pd.DataFrame(
                dict(
                    exp_id=rec["exp_id"],
                    soma=s,
                    dend=d,
                    source=both.source.to_numpy(),
                    cls=both.cls.to_numpy(),
                    onset_time=both.onset_time.to_numpy(),
                    half=both.half.to_numpy(),
                    amp_sd=both.amp_sd.to_numpy(),
                    partner_sd=both.partner_sd.to_numpy(),
                    light=light[fr].astype(int),
                    moving=moving[fr].astype(int),
                    hd_deg=hd[fr],
                    x_maze=x[fr],
                    y_maze=y[fr],
                )
            )
        )
    # Per soma, over all the dendrites given to it: a transient is joint when it is paired in at
    # least one of them, and soma only when it is unpaired, without a rise, in every one.
    soma_rows = []
    for s, per_dend in soma_classes.items():
        es, cls = by_roi[s], np.array(per_dend)
        joint, alone = (cls == "joint").any(axis=0), (cls == "soma_only").all(axis=0)
        use = joint | alone
        amp = es.amplitude.to_numpy()[use]
        key = dict(exp_id=rec["exp_id"], animal=rec["animal"], soma=s)
        row = dict(
            key,
            n_dend=len(per_dend),
            ev_joint=int(joint.sum()),
            ev_soma_only=int(alone.sum()),
            ev_other=int((~use).sum()),
            amp_sd_soma_only=float(np.median(amp[alone[use]]) / noise[s])
            if alone.any()
            else np.nan,
            amp_sd_joint=float(np.median(amp[joint[use]]) / noise[s]) if joint.any() else np.nan,
        )
        fr, only = es.frame.to_numpy()[use], alone[use]
        tuning(row, key, "soma", fr, only)
        # the same with the labels shuffled within thirds of transient size, because the
        # soma-only transients are the small ones
        third = np.searchsorted(np.quantile(amp, [1 / 3, 2 / 3]), amp) if amp.size else amp
        tuning(row, key, "soma_size", fr, only, size=third.astype(int), prefix="size_")
        soma_rows.append(row)
    print(rec["exp_id"], "pairs", len(rows), "somata", len(soma_rows), flush=True)
    return (
        pd.concat(events, ignore_index=True),
        pd.DataFrame(rows),
        shuffles,
        pd.DataFrame(soma_rows),
    )


def pooled_shares(counts: pd.DataFrame, animals) -> dict:
    """Share of each column of ``counts`` in the total over pairs, with a 95 % interval from
    the bootstrap over mice and then pairs. None for the interval with fewer than two mice."""
    v = counts.to_numpy(dtype=float)
    out = {"n_pairs": int(len(v)), "n_mice": int(pd.unique(np.asarray(animals)).size)}
    for i, name in enumerate(counts.columns):
        est = float(v[:, i].sum() / v.sum()) if v.sum() > 0 else None
        try:
            r = cell_test(v, animals, statistic=lambda m, i=i: float(m[:, i].sum() / m.sum()))
            out[name] = {"est": r["est"], "lo": r["lo"], "hi": r["hi"]}
        except ValueError:
            out[name] = {"est": est, "lo": None, "hi": None}
    return out


def over_pairs(values, animals, statistic=np.mean, null_value: float = 0.0) -> dict | None:
    """``cell_level.cell_test`` over pairs; None when it cannot be made (fewer than two mice)."""
    try:
        return cell_test(values, animals, statistic=statistic, null_value=null_value)
    except ValueError:
        return None


def pooled_over_pairs(items: list[dict], name: str) -> dict | None:
    """A statistic of the tuning comparison pooled over pairs (``pooled_permutation``), each
    pair weighted by its number of dendrite-only transients; also how many mice have a value
    above the mean of their shuffles."""
    if not items:
        return None
    obs = np.array([q[name] for q in items])
    null = np.stack([q[name + "_shuffles"] for q in items])
    n = np.array([q["n"] for q in items], dtype=float)
    out = pooled_permutation(obs, null, n)
    animal = np.array([q["animal"] for q in items])
    above = [
        float((n[animal == a] * (obs[animal == a] - null[animal == a].mean(axis=1))).sum()) > 0
        for a in np.unique(animal)
    ]
    out.update(transients=int(n.sum()), mice=len(above), mice_above_shuffles=int(sum(above)))
    return out


def at_random_times(items: list[dict], name: str, tail: str) -> dict | None:
    """The pooled test in the control in which the dendrite-only transients of every pair are
    put at random times of the same recording and state of the lights: in how many of the
    draws it gives p < 0.05 in the given tail, and the median value over the draws."""
    draws = sorted({q["draw"] for q in items})
    if not draws:
        return None
    res = [pooled_over_pairs([q for q in items if q["draw"] == j], name) for j in draws]
    return {
        "draws": len(res),
        "p_below_0.05": int(sum(r[tail] < 0.05 for r in res)),
        "median_est": float(np.median([r["est"] for r in res])),
        "range_est": [float(min(r["est"] for r in res)), float(max(r["est"] for r in res))],
        "median_null_mean": float(np.median([r["null_mean"] for r in res])),
    }


def no_nan(o):
    """``o`` with every float that is not finite replaced by None, for JSON read by a browser."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [no_nan(v) for v in o]
    return o


def tuning_summary(
    table: pd.DataFrame,
    shuffles: list[dict],
    unit: str,
    ids: tuple[str, ...],
    tuned_col: str,
    prefix: str = "",
) -> dict:
    """The comparison of the tuning of two classes of transients, for head direction and place.

    ``table`` has one row per ROI with the columns the comparison wrote (named with
    ``prefix``), ``unit`` names the comparison among the ``shuffles``, ``ids`` the columns that
    identify an ROI, and ``tuned_col`` the column with the p value of its head-direction tuning
    in stage 6. Pooled over ROIs (``pooled_over_pairs``), the same with the transients at
    random times (``at_random_times``), and one ROI at a time for the ROIs with
    MIN_CLASS_EVENTS transients of each class.
    """
    out: dict = {}
    is_tuned = (table[tuned_col] < 0.05).to_numpy()
    keys = set(zip(*(table[k] for k in ids), strict=True))
    tuned_keys = set(zip(*(table[is_tuned][k] for k in ids), strict=True))
    for kind in ("hd", "place"):
        col = f"{prefix}{kind}_"
        if col + "p" not in table:
            continue
        of_kind = [
            q
            for q in shuffles
            if q["unit"] == unit and q["kind"] == kind and tuple(q[k] for k in ids) in keys
        ]
        real = [q for q in of_kind if q["draw"] < 0]
        moved = [q for q in of_kind if q["draw"] >= 0]
        enough = (table[col + "n_only"] >= MIN_CLASS_EVENTS).to_numpy()
        t = table[enough]
        res = {
            "pooled_distance": pooled_over_pairs(real, "tv"),
            "distance_at_random_times": at_random_times(moved, "tv", "p_greater"),
            "one_by_one": {
                "rois": int(len(t)),
                "mice": int(t.animal.nunique()),
                "p_below_0.05": int((t[col + "p"] < 0.05).sum()),
                # against the 5 % expected without a difference
                "share_p_below_0.05": over_pairs(
                    (t[col + "p"] < 0.05).to_numpy(dtype=float), t.animal, null_value=0.05
                ),
                "mean_z": over_pairs(t[col + "z"].to_numpy(), t.animal),
                "median_tv": float(t[col + "tv"].median()) if len(t) else None,
                "median_tv_shuffled": float(t[col + "tv_null"].median()) if len(t) else None,
            },
        }
        if kind == "hd":
            res["pooled_alignment"] = pooled_over_pairs(real, "align")
            res["alignment_at_random_times"] = at_random_times(moved, "align", "p_less")
            real_t = [q for q in real if tuple(q[k] for k in ids) in tuned_keys]
            moved_t = [q for q in moved if tuple(q[k] for k in ids) in tuned_keys]
            tt = table[enough & is_tuned]
            res["tuned"] = {
                "rois_tuned": int(is_tuned.sum()),
                "distance": pooled_over_pairs(real_t, "tv"),
                "distance_at_random_times": at_random_times(moved_t, "tv", "p_greater"),
                "alignment": pooled_over_pairs(real_t, "align"),
                "alignment_at_random_times": at_random_times(moved_t, "align", "p_less"),
                "one_by_one": {
                    "rois": int(len(tt)),
                    "mice": int(tt.animal.nunique()),
                    "p_below_0.05": int((tt[col + "p"] < 0.05).sum()),
                    "p_dpd_below_0.05": int((tt[col + "p_dpd"] < 0.05).sum()),
                    "median_dpd": float(tt[col + "dpd"].median()) if len(tt) else None,
                    "median_dpd_shuffled": float(tt[col + "dpd_null"].median())
                    if len(tt)
                    else None,
                    "median_rho": float(tt[col + "rho"].median()) if len(tt) else None,
                },
            }
        out[kind] = res
    return out


def summarise(
    pairs: pd.DataFrame, pe: pd.DataFrame, shuffles: list[dict], somata: pd.DataFrame
) -> dict:
    """Numbers for the report from the table of all pairs, the table of chosen pairs, the
    shuffles of the tuning comparisons and the table of the somata with a dendrite."""
    chosen = pairs[pairs.sel].merge(pe, on=["exp_id", "animal", "soma", "dend"])
    enough = pairs[(pairs.n_soma >= MIN_EVENTS) & (pairs.n_dend >= MIN_EVENTS)]
    top = enough.groupby(["exp_id", "dend"]).frac_dend.max()
    out: dict = {
        "pairs_tested": int(len(enough)),
        "dendrites_tested": int(enough.groupby("exp_id").dend.nunique().sum()),
        "somas_tested": int(enough.groupby("exp_id").soma.nunique().sum()),
        # largest share of a dendrite's transients paired with those of any soma, in tenths
        "top_share_counts": np.histogram(top, np.arange(11) / 10)[0].tolist(),
        "putative_pairs": int(len(chosen)),
        "somas_paired": int(chosen.groupby("exp_id").soma.nunique().sum()),
        "recordings": int(chosen.exp_id.nunique()),
        "mice": int(chosen.animal.nunique()),
        "chosen_in_both_halves": int((chosen.sel_h0 & chosen.sel_h1).sum()),
        "same_unit": int(chosen.same_unit.sum()),
        "median": {
            k: float(chosen[k].median())
            for k in (
                "frac_soma",
                "frac_dend",
                "jaccard",
                "lag_median_s",
                "amp_rho",
                "gap_px",
                "dist_px",
                "ctrl_soma",
                "ctrl_dend",
            )
        },
    }
    if chosen.empty:
        return out
    names = ["ev_" + c for c in CLASSES]
    out["shares"] = pooled_shares(chosen[names], chosen.animal)
    detected = pd.DataFrame(
        {
            "joint": chosen.ev_joint,
            "soma_unpaired": chosen.ev_soma_sub + chosen.ev_soma_only,
            "dend_unpaired": chosen.ev_dend_sub + chosen.ev_dend_only,
        }
    )
    out["shares_as_detected"] = pooled_shares(detected, chosen.animal)
    # of the transients of the soma, and of those of the dendrite
    out["shares_of_soma_transients"] = pooled_shares(
        chosen[["ev_joint", "ev_soma_sub", "ev_soma_only"]], chosen.animal
    )
    out["shares_of_dendrite_transients"] = pooled_shares(
        chosen[["ev_joint", "ev_dend_sub", "ev_dend_only"]], chosen.animal
    )
    per_pair = chosen[names].div(chosen[names].sum(axis=1), axis=0)
    out["shares_per_pair_quartiles"] = {
        n: [float(q) for q in per_pair[n].quantile([0.25, 0.5, 0.75])] for n in names
    }
    held = []  # pairs chosen in one half, their transients counted in the other
    for k in (0, 1):
        part = pairs[pairs[f"sel_h{k}"]].merge(pe, on=["exp_id", "animal", "soma", "dend"])
        held.append(
            part[[f"{n}_h{1 - k}" for n in names]]
            .set_axis(names, axis=1)
            .assign(animal=part.animal)
        )
    held = pd.concat(held, ignore_index=True)
    out["shares_held_out"] = pooled_shares(held[names], held.animal)
    out["amp_sd_dend_only_minus_joint"] = over_pairs(
        (chosen.amp_sd_dend_only - chosen.amp_sd_joint).to_numpy(), chosen.animal
    )
    out["dendrite_only_vs_joint"] = tuning_summary(
        chosen, shuffles, "dend", ("exp_id", "soma", "dend"), "hd_p_dend"
    )
    # per soma, over all its dendrites
    tuned = chosen.drop_duplicates(["exp_id", "soma"])[["exp_id", "soma", "hd_p_soma"]]
    somata = somata.merge(tuned, on=["exp_id", "soma"])
    out["somata"] = {
        "somata": int(len(somata)),
        "mice": int(somata.animal.nunique()),
        "shares": pooled_shares(somata[["ev_joint", "ev_soma_only", "ev_other"]], somata.animal),
        "amp_sd_soma_only_minus_joint": over_pairs(
            (somata.amp_sd_soma_only - somata.amp_sd_joint).to_numpy(), somata.animal
        ),
    }
    out["soma_only_vs_joint"] = tuning_summary(
        somata, shuffles, "soma", ("exp_id", "soma"), "hd_p_soma"
    )
    out["soma_only_vs_joint_size_held"] = tuning_summary(
        somata, shuffles, "soma_size", ("exp_id", "soma"), "hd_p_soma", prefix="size_"
    )
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    pairs = pd.read_csv(OUT / "pairs.csv", dtype={"animal": str})
    pairs["sel"] = choose(pairs)
    for k in (0, 1):
        pairs[f"sel_h{k}"] = choose(pairs, f"_h{k}", MIN_EVENTS // 2)
    any_sel = pairs[pairs.sel | pairs.sel_h0 | pairs.sel_h1]
    jobs = [
        (n, rec, any_sel[any_sel.exp_id == rec["exp_id"]])
        for n, rec in enumerate(recordings())
        if (any_sel.exp_id == rec["exp_id"]).any()
    ]
    if not jobs:
        raise SystemExit("no pair meets the criteria")
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(one, jobs))
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "events.csv", index=False)
    pe = pd.concat([r[1] for r in res], ignore_index=True)
    pe["animal"] = pe.animal.astype(str)
    table = pairs.merge(pe, on=["exp_id", "animal", "soma", "dend"])
    table.to_csv(OUT / "pair-events.csv", index=False)
    somata = pd.concat([r[3] for r in res], ignore_index=True)
    somata["animal"] = somata.animal.astype(str)
    somata.to_csv(OUT / "soma-events.csv", index=False)
    summary = summarise(pairs, pe, [q for r in res for q in r[2]], somata)
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    # for the main findings page (build.py): the summary and the chosen pairs
    cols = ["animal", "celltype", "frac_dend", "frac_soma", "gap_px", "sel_h0", "sel_h1"]
    page = {
        "summary": summary,
        "pairs": json.loads(table[table.sel][cols].to_json(orient="records")),
    }
    with open(F / "data" / "somadend.json", "w") as f:
        json.dump(no_nan(page), f, separators=(",", ":"), allow_nan=False)
    print(json.dumps(summary, indent=1))
