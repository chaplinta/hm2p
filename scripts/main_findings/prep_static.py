"""Injection sites, slice ephys and morphology, from the reviewed tables of 2026-12-25/26, as JSON for the report."""

import base64
import io
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage.measure import approximate_polygon, find_contours

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[2])))
OUT = ROOT / "results/main-findings/data"
V = 0.025
MID = 5.6875
sys.path.insert(0, str(ROOT / "scripts" / "anatomy"))
sys.path.insert(0, str(ROOT / "src"))
import make_injection_report as mir

from hm2p.anatomy import site_qc as sq


def polys(mask, sm=0.7, tol=0.35, scale=lambda p: p, minlen=8):
    m = np.pad(ndimage.gaussian_filter(mask.astype(float), sm), 1)
    out = []
    for c in find_contours(m, 0.5):
        if len(c) >= minlen:
            out.append(
                [[round(float(x), 3) for x in p] for p in scale(approximate_polygon(c - 1, tol))]
            )
    return out


def b64(im, fmt="PNG", **k):
    b = io.BytesIO()
    im.save(b, fmt, **k)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def r(v, n=3):
    return (
        None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), n)
    )


# ---------------- injection sites
T = pd.read_csv(ROOT / "results/anatomy/injection_sites.csv", dtype={"animal_id": str})
atlas = sq.load_atlas(Path(mir.DEFAULT_ATLAS).expanduser())
if atlas is None:
    print([n for n in dir(sq) if not n.startswith("_")])
    print([n for n in dir(mir) if n.isupper()])
    raise SystemExit
top = mir.surface_labels(atlas.annotation)
n_ml = top.shape[1]
tomm = lambda p: np.c_[(p[:, 1] - (n_ml - 1) / 2) * V, p[:, 0] * V]  # noqa: E731
areas = {
    k: polys(np.isin(top, atlas.ids_under(k)), 0.7, 0.4, tomm) for k in ("RSPd", "RSPv", "RSPagl")
}
sites = []
for _, q in T.iterrows():
    a = q.animal_id
    p = np.load(ROOT / f"results/anatomy/panels/{a}.npz")
    side = q.side
    ext = p["extent"]
    img = p["image"]
    lo, hi = float(p["vmin"]), float(p["vmax"])
    tosec = lambda c, e=ext, s=img.shape: np.c_[
        (c[:, 1] + 0.5) / s[1] * 1.0, (c[:, 0] + 0.5) / s[0]
    ]  # noqa: E731  fractions of the section image
    g = np.clip((img - lo) / (hi - lo), 0, 1)
    sec = b64(
        Image.fromarray((255 * g).astype(np.uint8)).resize((480, 272), Image.BICUBIC),
        "JPEG",
        quality=78,
    )
    other = "L" if side == "R" else "R"
    ok = bool(q.expr_distinct)
    sites.append(
        dict(
            animal=a,
            type=q.celltype,
            side=side,
            distinct=ok,
            ap=r(q.expr_center_ap_mm) if ok else r(q.center_ap_mm),
            ml=r(q.expr_ml_from_midline_mm) if ok else r(q.ml_from_midline_mm),
            diam=r(q.expr_equiv_diameter_um, 0) if ok else None,
            depth=r(q.expr_extent_dv_um, 0) if ok else None,
            vol=r(q.expr_volume_mm3, 4) if ok else None,
            rspd=r(q.expr_frac_rspd, 2) if ok else None,
            fov=r(q.fov_in_rspd, 2) if ok else None,
            outline=polys(
                ndimage.binary_fill_holes(mir._right_half(p["shadow"], side)), 0.7, 0.3, tomm
            )
            if ok
            else [],
            second=polys(
                ndimage.binary_fill_holes(mir._right_half(p["other_shadow"], other)),
                0.7,
                0.3,
                tomm,
            )
            if bool(q.other_distinct)
            else [],
            sec=sec,
            sec_rspd=polys(p["rspd"], 0.6, 0.3, tosec),
            sec_site=polys(p["site"], 0.6, 0.3, tosec, 4) if ok else [],
            sec_mm=[r(x) for x in ext],
        )
    )
G = pd.read_csv(ROOT / "results/anatomy/group_comparison.csv")
ren = {}
for k in ("above_penk", "above_nonpenk", "behind_penk", "behind_nonpenk"):
    im = Image.open(ROOT / f"results/anatomy/3d/renders/expression/{k}.png").convert("RGB")
    im.thumbnail((620, 620))
    ren[k] = b64(im, "JPEG", quality=80)
inj = dict(
    areas=areas,
    sites=sites,
    groups=[
        {k: (r(v, 4) if isinstance(v, (int, float)) else v) for k, v in x.items()}
        for x in G.to_dict("records")
    ],
    renders=ren,
)
# ---------------- ephys and morphology
P = ROOT / "results/patching_review"
S = json.load(open(P / "stats.json"))
EC = pd.read_csv(P / "ephys_cells.csv")
EA = json.load(open(P / "ephys_arrays.json"))
MC = pd.read_csv(P / "morph_cells.csv")
MA = json.load(open(P / "morph_arrays.json"))
keep = (
    "metric",
    "label",
    "unit",
    "family",
    "n_pos",
    "n_neg",
    "med_pos",
    "med_neg",
    "delta_all",
    "p_all",
    "q_all",
    "med_w_pos",
    "med_w_neg",
    "delta_within",
    "p_within",
    "rho_z",
    "delta_pos_mice",
    "delta_neg_mice",
)
row = lambda x: {
    k: (r(x[k], 4) if isinstance(x.get(k), (int, float)) else x.get(k)) for k in keep if k in x
}  # noqa: E731
ecells = []
for _, c in EC.iterrows():
    a = EA[str(int(c.cell_index))]
    tr = {
        k: dict(amp=v["amp"], v=[round(x, 1) for x in v["v"][::2]])
        for k, v in a["iv_traces"].items()
        if v
    }
    ecells.append(
        dict(
            cell=int(c.cell_index),
            type=c.cell_type,
            mouse=c.animal_id[-7:],
            age=int(c.age_days),
            flag=bool(c.qc_fail),
            amps=a["iv_amps"],
            counts=a["iv_counts"],
            ap=[round(x, 1) for x in a["ap1_wave"][::2]],
            traces=tr,
            m={k["metric"]: r(c[k["metric"]], 4) for k in S["ephys"]},
        )
    )
mcells = []
for _, c in MC.iterrows():
    a = MA[str(int(c.cell_index))]
    seg = lambda x: [
        None if (p is None or p[0] is None) else [round(p[0]), round(p[1]), round(p[2])] for p in x
    ]  # noqa: E731
    mcells.append(
        dict(
            cell=int(c.cell_index),
            type=c.cell_type,
            mouse=c.animal_id[-7:],
            depth=r(c.depth_pial, 0),
            z=r(c.rev_z_extent, 0),
            api=seg(a["api_xyz"]),
            bas=seg(a["bas_xyz"]),
            soma=[
                [round(p[0], 1), round(p[1], 1)] for p in a["soma_xyz"] if p and p[0] is not None
            ],
            surf=[[round(p[0]), round(p[1])] for p in a["surface"][::4] if p and p[0] is not None],
            ar=a["api_sholl_r"],
            an=a["api_sholl_n"],
            br=a["bas_sholl_r"],
            bn=a["bas_sholl_n"],
            m={
                k["metric"]: r(c[k["metric"]], 4)
                for k in S["morph_review"] + S["morph_legacy"]
                if k["metric"] in c
            },
        )
    )
eph = dict(
    cells=ecells,
    stats=[row(x) for x in S["ephys"]],
    held=dict(
        auc=S["held_out"]["auc"],
        p1=S["held_out"]["p_one_sided"],
        p2=S["held_out"]["p_two_sided"],
        test=S["held_out"]["test"],
        auc14=S["held_out_matlab"]["auc"],
        p14=S["held_out_matlab"]["p_two_sided"],
        aucqc=S["held_out_qc_pass"]["auc"],
        pqc=S["held_out_qc_pass"]["p_two_sided"],
    ),
)
mor = dict(
    cells=mcells,
    review=[row(x) for x in S["morph_review"]],
    legacy=[row(x) for x in S["morph_legacy"]],
)
for n, d in (("inj", inj), ("ephys", eph), ("morph", mor)):
    s = json.dumps(d, separators=(",", ":"), allow_nan=False, default=float)
    (OUT / f"{n}.json").write_text(s)
    print(n, round(len(s) / 1e6, 2), "MB")
print(
    ecells[0]["m"],
    len(ecells),
    len(mcells),
    {k: len(v) for k, v in ecells[0]["traces"].items()},
    "sweep points",
    len(ecells[0]["traces"]["hyp"]["v"]),
    "| None gaps in tree:",
    sum(p is None for p in mcells[0]["api"]),
)
