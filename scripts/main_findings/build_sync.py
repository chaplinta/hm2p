"""Stage 5 on local files: kinematics.h5 of 2026-12-27, ca.h5 of 2026-12-27, timestamps.h5. No syllables (added later). Nothing is uploaded."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[2])))
N = ROOT / "results/rerun-2026-12-26"
OUT = ROOT / "results/main-findings-2026-12-28/sync"


def one(e):
    from hm2p.sync.align import run

    q = e.split("_")
    rel = f"sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}"
    out = OUT / rel / "sync.h5"
    ca = N / "calcium" / rel / "ca.h5"
    if out.exists():
        return e, "there"
    if not ca.exists():
        return e, "no ca.h5 yet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    run(
        kinematics_h5=N / "kinematics" / rel / "kinematics.h5",
        ca_h5=ca,
        session_id=rel,
        output_path=tmp,
        timestamps_h5=ROOT / "data/s3/hm2p-derivatives/movement" / rel / "timestamps.h5",
    )
    os.replace(tmp, out)
    return e, "made"


if __name__ == "__main__":
    ex = [r["exp_id"] for r in csv.DictReader(open(ROOT / "metadata/experiments.csv", newline=""))]
    with ProcessPoolExecutor(4) as p:
        res = list(p.map(one, ex))
    print({s: sum(1 for _, x in res if x == s) for s in {x for _, x in res}})
    print([e for e, s in res if s.startswith("no")])
