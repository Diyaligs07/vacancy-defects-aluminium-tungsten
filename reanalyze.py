"""
Recompute peak stress and strain-at-peak from the saved curve.txt files.

Why: study.py originally took the GLOBAL maximum of the stress-strain curve. When a
crystal reloads after the first stress drop (seen for W and for Al at 5 %), a later,
higher peak can be picked by mistake. This script instead uses the FIRST major peak:
the maximum of the curve before the stress first falls more than DROP (10 %) below
its running maximum.

No simulations are rerun. summary.json files are updated in place; the old values
are kept as sigma_max_global / eps_max_global.

Usage (from vacancy_md/):
    python scripts/reanalyze.py
    python scripts/analyze.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
WINDOW = 25     # smoothing window (samples of 20 steps)
DROP = 0.10     # a fall of 10 % below the running maximum ends the first peak


def first_peak(curve_file):
    d = np.loadtxt(str(curve_file), comments="#")
    strain, sxx = d[:, 1], d[:, 2]
    sm = np.convolve(sxx, np.ones(WINDOW) / WINDOW, mode="valid")
    st = strain[WINDOW // 2: WINDOW // 2 + len(sm)]
    run_max = np.maximum.accumulate(sm)
    started = run_max > 0.3 * sm.max()          # ignore noise near zero stress
    drops = np.where(started & (sm < (1 - DROP) * run_max))[0]
    end = int(drops[0]) if len(drops) else len(sm)
    i = int(np.argmax(sm[:end]))
    ig = int(np.argmax(sm))
    return float(sm[i]), float(st[i]), float(sm[ig]), float(st[ig])


def main():
    rows = []
    for summ in sorted(RES.glob("*/c*_s*/summary.json")):
        curve = summ.parent / "curve.txt"
        if not curve.exists():
            continue
        r = json.loads(summ.read_text())
        s1, e1, sg, eg = first_peak(curve)
        r.setdefault("sigma_max_global", sg)
        r.setdefault("eps_max_global", eg)
        if abs(s1 - sg) > 1e-6:
            print("  %s: first peak %.2f GPa at strain %.3f  (old global pick: %.2f GPa at %.3f)"
                  % (summ.parent.relative_to(RES), s1, e1, sg, eg))
        r["sigma_max"], r["eps_max"] = s1, e1
        summ.write_text(json.dumps(r, indent=2))
        rows.append(r)

    if not rows:
        raise SystemExit("No summary.json + curve.txt pairs found under results/")

    df = pd.DataFrame(rows)
    cols = ["C11", "C12", "C44", "sigma_max", "eps_max"]
    for mat, g in df.groupby("material"):
        print("\n=== %s: mean +- std over seeds (after correction) ===" % mat)
        print(g.groupby("conc")[cols].agg(["mean", "std"]).round(3).to_string())
    print("\nNow run:  python scripts/analyze.py")


if __name__ == "__main__":
    main()