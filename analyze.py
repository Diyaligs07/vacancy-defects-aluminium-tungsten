"""
Aggregate all finished runs, make plots and print degradation rates.

Usage (from vacancy_md/):
    python scripts/analyze.py
Outputs: results/summary_<mat>.csv and results/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PANELS = [("E100", "E[100]  (from C_ij)"), ("G", "Shear modulus G (VRH)"),
          ("B", "Bulk modulus B"), ("sigma_max", "Peak tensile stress")]
COLORS = {"Al": "#3b6fd4", "W": "#e0713a"}


def load(mat):
    rows = [json.loads(p.read_text()) for p in sorted((RES / mat).glob("c*_s*/summary.json"))]
    return pd.DataFrame(rows) if rows else None


def smooth(y, w=25):
    return np.convolve(y, np.ones(w) / w, mode="valid")


def main():
    data = {m: load(m) for m in ("Al", "W") if (RES / m).exists()}
    data = {m: d for m, d in data.items() if d is not None}
    if not data:
        raise SystemExit("No finished runs found in results/<material>/")

    props = [p for p, _ in PANELS] + ["nu", "E_tensile", "eps_max"]
    stats = {}
    for mat, df in data.items():
        g = df.groupby("conc")[props].agg(["mean", "std"])
        g.to_csv(RES / f"summary_{mat}.csv")
        stats[mat] = g
        print(f"\n=== {mat}: mean +- std over seeds ===")
        print(g.round(3).to_string())

    # normalized properties vs vacancy %
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    print("\nDegradation rate (% loss of property per 1% vacancies, linear fit):")
    for ax, (prop, title) in zip(axes.flat, PANELS):
        for mat, g in stats.items():
            conc = g.index.values.astype(float)
            mean = g[(prop, "mean")].values
            std = g[(prop, "std")].fillna(0).values
            if 0 not in conc:
                continue
            ref = mean[list(conc).index(0)]
            ax.errorbar(conc, mean / ref, yerr=std / ref, marker="o", capsize=3,
                        color=COLORS[mat], label=mat)
            slope = np.polyfit(conc, mean / ref, 1)[0]
            print(f"  {mat:>2} {prop:<10} {-100 * slope:6.2f} %/%")
        ax.set_title(title)
        ax.set_xlabel("vacancy concentration (%)")
        ax.set_ylabel("normalized to 0 % vacancies")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "normalized_properties.png", dpi=200)

    # stress-strain overlay (seed 1)
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4.2), squeeze=False)
    for ax, mat in zip(axes[0], data):
        runs = sorted((RES / mat).glob("c*_s1/curve.txt"),
                      key=lambda p: float(p.parent.name.split("_")[0][1:]))
        cmap = plt.cm.viridis(np.linspace(0, 0.9, max(len(runs), 1)))
        for color, p in zip(cmap, runs):
            d = np.loadtxt(p, comments="#")
            w = 25
            ax.plot(d[w // 2: w // 2 + len(smooth(d[:, 2])), 1], smooth(d[:, 2]),
                    color=color, label=p.parent.name.split("_")[0][1:] + " %")
        ax.set_title(f"{mat}: tensile stress-strain, [100], 300 K")
        ax.set_xlabel("engineering strain")
        ax.set_ylabel("stress (GPa)")
        ax.grid(alpha=0.3)
        ax.legend(title="vacancies")
    fig.tight_layout()
    fig.savefig(FIG / "stress_strain.png", dpi=200)
    print(f"\nFigures saved in {FIG}")


if __name__ == "__main__":
    main()