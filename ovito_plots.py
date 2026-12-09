"""
Dislocation density and PTM structure fractions vs strain, from OVITO exports.

Input: one OVITO "table of values" text file per case (ALL frames, seed 1), saved as
    results/ovito/Al_0.txt  Al_1.txt  Al_5.txt  W_0.txt  W_1.txt  W_5.txt
Output: results/figures/dislocation_density.png, results/figures/ptm_fractions.png
        and a summary table printed to the terminal.

Usage (from vacancy_md/):
    python scripts/ovito_plots.py
"""
import json
import shlex
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OV = ROOT / "results" / "ovito"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DT, RATE = 0.002, 0.001          # ps, strain per ps (same as study.py defaults)
METALS = ("Al", "W")
CONCS = (0, 1, 5)
COLORS = {0: "#3b6fd4", 1: "#2ca58d", 5: "#e0713a"}
PTM = "PolyhedralTemplateMatching.counts."


def load(path):
    names, rows = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            names = shlex.split(line[1:])
        else:
            rows.append(line.split())
    if names is None or not rows:
        raise ValueError("no header/data found in %s" % path)
    cols = {}
    for j, name in enumerate(names):
        try:
            cols[name] = np.array([float(r[j]) for r in rows])
        except (ValueError, IndexError):
            pass                                  # e.g. the SourceFile column
    order = np.argsort(cols["Timestep"])
    cols = {k: v[order] for k, v in cols.items()}
    cols["strain"] = (cols["Timestep"] - cols["Timestep"][0]) * DT * RATE
    cols["rho"] = (cols["DislocationAnalysis.total_line_length"]
                   / cols["DislocationAnalysis.cell_volume"] * 1e20)      # m^-2
    return cols


def peak_strain(metal, conc):
    p = ROOT / "results" / metal / ("c%g_s1" % conc) / "summary.json"
    return json.loads(p.read_text())["eps_max"] if p.exists() else None


def main():
    data = {}
    for m in METALS:
        for c in CONCS:
            f = OV / ("%s_%g.txt" % (m, c))
            if f.exists():
                data[(m, c)] = load(f)
            else:
                print("missing:", f)
    if not data:
        raise SystemExit("No OVITO exports found in %s" % OV)

    # ---- dislocation density vs strain
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axes, METALS):
        for c in CONCS:
            if (m, c) not in data:
                continue
            d = data[(m, c)]
            ax.plot(d["strain"], d["rho"] / 1e16, color=COLORS[c], label="%g %%" % c)
            eps = peak_strain(m, c)
            if eps is not None:
                ax.axvline(eps, color=COLORS[c], ls=":", alpha=0.6)
        ax.set_title("%s: DXA dislocation density" % m)
        ax.set_xlabel("engineering strain")
        ax.set_ylabel("density (10$^{16}$ m$^{-2}$)")
        ax.grid(alpha=0.3)
        ax.legend(title="vacancies")
    fig.text(0.5, -0.01, "dotted lines: strain at first stress peak", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "dislocation_density.png", dpi=200, bbox_inches="tight")

    # ---- PTM structure fractions vs strain
    fig, axes = plt.subplots(len(METALS), len(CONCS), figsize=(13, 7), squeeze=False)
    for i, m in enumerate(METALS):
        for j, c in enumerate(CONCS):
            ax = axes[i][j]
            ax.set_title("%s, %g %% vacancies" % (m, c))
            if (m, c) not in data:
                ax.axis("off")
                continue
            d = data[(m, c)]
            keys = [k for k in d if k.startswith(PTM)]
            total = sum(d[k] for k in keys)
            for k in keys:
                frac = d[k] / total
                if frac.max() > 0.02:
                    ax.plot(d["strain"], frac, label=k[len(PTM):])
            eps = peak_strain(m, c)
            if eps is not None:
                ax.axvline(eps, color="k", ls=":", alpha=0.5)
            ax.set_xlabel("engineering strain")
            ax.set_ylabel("atom fraction")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ptm_fractions.png", dpi=200)

    # ---- summary table
    print("\n%-8s %-22s %-22s %-14s" % ("case", "max density (m^-2)", "final density (m^-2)", "final OTHER %"))
    for (m, c), d in sorted(data.items()):
        keys = [k for k in d if k.startswith(PTM)]
        total = sum(d[k] for k in keys)
        other = 100 * d[PTM + "OTHER"][-1] / total[-1] if PTM + "OTHER" in d else float("nan")
        print("%-8s %-22.3e %-22.3e %-14.1f" % ("%s %g%%" % (m, c), d["rho"].max(), d["rho"][-1], other))
    print("\nFigures saved in", FIG)


if __name__ == "__main__":
    main()