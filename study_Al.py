"""
Vacancy study driver: loops over vacancy concentrations x random seeds for one material.

For each (concentration, seed):
  1. build supercell, delete random atoms (exact fraction), relax box + atoms at 0 K
  2. elastic constants C11, C12, C44 (small-strain, 0 K) -> VRH B, G, E, nu
  3. tensile test along x at 300 K (NPT equilibration, then constant strain rate,
     lateral directions at zero pressure) -> stress-strain curve, E_tensile,
     peak stress, strain at peak
Results go to results/<material>/c<conc>_s<seed>/ ; finished runs are skipped,
so you can stop and restart safely.

Usage (from vacancy_md/):
    python scripts/study.py Al --conc 0 2 --seeds 1 --n 6 --maxstrain 0.15 --eqsteps 2000   # quick test
    python scripts/study.py Al --conc 0 0.1 0.5 1 2 5 --seeds 3                              # full run
Add --dump to write an atom dump (for OVITO) for seed 1 of every concentration.
Needs validate.py in the same folder (and a finished validation run, for a0).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from validate_Al import ELASTIC, EPS, MATERIALS, POTENTIAL_BLOCK, fill, find_lmp, run_lammps, vrh

ROOT = Path(__file__).resolve().parent.parent
POT_DIR = ROOT / "potentials"
OUT_DIR = ROOT / "results"
DEFAULT_N = {"Al": 10, "W": 12}          # supercell repeats (Al 4000 atoms, W 3456 atoms)
ATOMS_PER_CELL = {"fcc": 4, "bcc": 2}
DT = 0.002                                # ps (2 fs)

RELAX_VAC = """
units metal
boundary p p p
atom_style atomic
lattice @LAT@ @A0@
region box block 0 @N@ 0 @N@ 0 @N@
create_box 1 box
create_atoms 1 box
mass 1 @MASS@
""" + POTENTIAL_BLOCK + """
@DELETE@
thermo 100
thermo_style custom step pe lx press
fix rlx all box/relax iso 0.0 vmax 0.001
min_style cg
minimize 1e-12 1e-12 20000 100000
unfix rlx
minimize 1e-12 1e-12 20000 100000
print "RESULT natoms $(atoms:%.0f)"
print "RESULT lx $(lx:%.6f)"
write_data relaxed.data
"""

TENSILE = """
units metal
boundary p p p
atom_style atomic
read_data relaxed.data
""" + POTENTIAL_BLOCK + """
timestep @DT@
velocity all create 300.0 @VSEED@ dist gaussian
fix eq all npt temp 300.0 300.0 0.2 iso 0.0 0.0 2.0
thermo 1000
thermo_style custom step temp pe lx press
run @EQ@
unfix eq

variable L0 equal $(lx)
variable strain equal (lx-v_L0)/v_L0
variable stp equal step
variable tmp equal temp
variable sxx equal -pxx/10000
variable syy equal -pyy/10000
variable szz equal -pzz/10000

fix npt all npt temp 300.0 300.0 0.2 y 0.0 0.0 2.0 z 0.0 0.0 2.0
fix def all deform 1 x erate @RATE@ remap x
@DUMP@
fix out all print 20 "${stp} ${strain} ${sxx} ${syy} ${szz} ${tmp}" file curve.txt screen no title "# step strain sxx_GPa syy_GPa szz_GPa T_K"
thermo 5000
thermo_style custom step temp pe lx pxx
run @STEPS@
"""


def tensile_metrics(curve_file, window=25):
    d = np.loadtxt(curve_file, comments="#")
    strain, sxx = d[:, 1], d[:, 2]
    fit = (strain >= 0.0) & (strain <= 0.01)
    E = np.polyfit(strain[fit], sxx[fit], 1)[0]
    smooth = np.convolve(sxx, np.ones(window) / window, mode="valid")
    i = int(np.argmax(smooth))
    return dict(E_tensile=float(E), sigma_max=float(smooth[i]),
                eps_max=float(strain[i + window // 2]))


def run_case(lmp, mat, m, conc, seed, args, matdir, a0):
    rundir = matdir / f"c{conc:g}_s{seed}"
    summary = rundir / "summary.json"
    if summary.exists():
        print(f"  skip c={conc:g}% seed={seed} (done)")
        return
    rundir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    n = args.n or DEFAULT_N[mat]
    ideal = n ** 3 * ATOMS_PER_CELL[m["lat"]]
    lseed = 12345 + 977 * seed + int(round(conc * 1000))
    delete = ("" if conc == 0 else
              f"delete_atoms random fraction {conc / 100} yes all NULL {lseed}")
    common = dict(LAT=m["lat"], A0=a0, N=n, MASS=m["mass"], PSTYLE=m["pstyle"],
                  POT=f"../{m['potfile']}", ELEM=m["elem"])

    # 1. build + relax
    rel = run_lammps(lmp, rundir, "relax", fill(RELAX_VAC, DELETE=delete, **common))
    box_len = rel["lx"]

    # 2. elastic constants
    stress = {}
    for mode in ("xx", "xy"):
        for sign in (+1, -1):
            if mode == "xx":
                deform = f"change_box all x scale {1 + sign * EPS} remap"
            else:
                deform = f"change_box all xy delta {sign * EPS * box_len} remap units box"
            tag = f"elastic_{mode}_{'p' if sign > 0 else 'm'}"
            out = run_lammps(lmp, rundir, tag, fill(ELASTIC, DEFORM=deform, **common))
            stress[(mode, sign)] = {k: -v * 1e-4 for k, v in out.items()}   # GPa
    C11 = (stress[("xx", 1)]["pxx"] - stress[("xx", -1)]["pxx"]) / (2 * EPS)
    C12 = (stress[("xx", 1)]["pyy"] - stress[("xx", -1)]["pyy"]) / (2 * EPS)
    C44 = (stress[("xy", 1)]["pxy"] - stress[("xy", -1)]["pxy"]) / (2 * EPS)

    # 3. tensile test at 300 K
    steps = int(args.maxstrain / (args.rate * DT))
    dump = ""
    if args.dump and seed == 1:
        dump = ("dump d all custom 5000 tensile.lammpstrj id type x y z\n"
                "dump_modify d sort id")
    run_lammps(lmp, rundir, "tensile",
               fill(TENSILE, DT=DT, VSEED=lseed, EQ=args.eqsteps, RATE=args.rate,
                    STEPS=steps, DUMP=dump, **common))
    tm = tensile_metrics(rundir / "curve.txt")

    res = dict(material=mat, conc=conc, seed=seed, natoms=int(rel["natoms"]),
               vac_actual_pct=100 * (1 - rel["natoms"] / ideal),
               a_eff=box_len / n, C11=C11, C12=C12, C44=C44, **vrh(C11, C12, C44), **tm,
               runtime_s=time.time() - t0)
    summary.write_text(json.dumps(res, indent=2))
    print(f"  done c={conc:g}% seed={seed}: E100={res['E100']:.1f} GPa, "
          f"sigma_max={res['sigma_max']:.2f} GPa, {res['runtime_s'] / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("material", choices=list(MATERIALS))
    ap.add_argument("--conc", type=float, nargs="+", default=[0, 0.5, 1, 2, 5],
                    help="vacancy concentrations in percent")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=None, help="supercell repeats per side")
    ap.add_argument("--maxstrain", type=float, default=0.25)
    ap.add_argument("--rate", type=float, default=0.001, help="strain rate per ps (0.001 = 1e9 /s)")
    ap.add_argument("--eqsteps", type=int, default=10000)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    m = MATERIALS[args.material]
    lmp = find_lmp()
    matdir = OUT_DIR / args.material
    matdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(POT_DIR / m["potfile"], matdir / m["potfile"])

    val = OUT_DIR / f"validation_{args.material}" / "validation.json"
    a0 = json.loads(val.read_text())["a0"] if val.exists() else m["a0"]
    print(f"{args.material}: a0 = {a0:.5f} A, n = {args.n or DEFAULT_N[args.material]}")

    for conc in args.conc:
        for seed in range(1, args.seeds + 1):
            run_case(lmp, args.material, m, conc, seed, args, matdir, a0)
    print("All requested runs finished.")


if __name__ == "__main__":
    main()