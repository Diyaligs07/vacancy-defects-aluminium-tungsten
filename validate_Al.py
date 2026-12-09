"""
Perfect-crystal validation with LAMMPS (0 K).

Computes for one material:
  - relaxed lattice constant and cohesive energy
  - C11, C12, C44 (central finite differences of stress vs. small strain)
  - Voigt-Reuss-Hill B, G, E, nu  (+ directional E[100])
  - single-vacancy formation energy

Usage (from the vacancy_md folder):
    python scripts/validate.py Al

Put this file in vacancy_md/scripts/ and the potential in vacancy_md/potentials/.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\kvgir\OneDrive\Desktop\vacancy_md\potentials\Al99.eam.alloy").resolve().parent.parent
POT_DIR = ROOT / "potentials"
OUT_DIR = ROOT / "results"

# ---------------------------------------------------------------- materials
# Edit potfile / pstyle for W once you have checked the NIST usage note.
MATERIALS = {
    "Al": dict(
        lat="fcc", a0=4.05, mass=26.9815, elem="Al",
        pstyle="eam/alloy", potfile="Al99.eam.alloy", nrep=6,
        ref=dict(a0=4.05, ecoh=3.39, C11=107.3, C12=60.08, C44=28.3, evac=0.67),
    ),
    "W": dict(
        lat="bcc", a0=3.165, mass=183.84, elem="W",
        pstyle="eam/fs", potfile="EDIT_ME", nrep=8,
        ref=dict(a0=3.165, ecoh=8.90, C11=522, C12=204, C44=161, evac=3.5),
    ),
}

EPS = 1e-3  # strain magnitude for elastic constants

# ------------------------------------------------------- LAMMPS input templates
# Placeholders look like @NAME@ (so LAMMPS $-syntax is left alone).
POTENTIAL_BLOCK = """
pair_style @PSTYLE@
pair_coeff * * @POT@ @ELEM@
neighbor 2.0 bin
neigh_modify delay 0 every 1 check yes
"""

RELAX = """
units metal
boundary p p p
atom_style atomic
lattice @LAT@ @A0@
region box block 0 @N@ 0 @N@ 0 @N@
create_box 1 box
create_atoms 1 box
mass 1 @MASS@
""" + POTENTIAL_BLOCK + """
thermo 50
thermo_style custom step pe lx press
fix rlx all box/relax iso 0.0 vmax 0.001
min_style cg
minimize 1e-14 1e-14 20000 100000
unfix rlx
minimize 1e-14 1e-14 20000 100000
print "RESULT a0 $(lx/@N@:%.6f)"
print "RESULT ecoh $(-pe/atoms:%.6f)"
print "RESULT natoms $(atoms:%.0f)"
write_data relaxed.data
"""

ELASTIC = """
units metal
boundary p p p
atom_style atomic
read_data relaxed.data
change_box all triclinic
""" + POTENTIAL_BLOCK + """
@DEFORM@
thermo 50
thermo_style custom step pe pxx pyy pxy
min_style cg
minimize 1e-14 1e-14 20000 100000
print "RESULT pxx $(pxx:%.6f)"
print "RESULT pyy $(pyy:%.6f)"
print "RESULT pxy $(pxy:%.6f)"
"""

VACANCY = """
units metal
boundary p p p
atom_style atomic
read_data relaxed.data
""" + POTENTIAL_BLOCK + """
thermo 50
thermo_style custom step pe press
run 0
variable E0 equal $(pe)
variable N equal $(atoms)
group one id 1
delete_atoms group one
fix rlx all box/relax iso 0.0 vmax 0.001
min_style cg
minimize 1e-14 1e-14 20000 100000
print "RESULT evac $(pe-(v_N-1)/v_N*v_E0:%.6f)"
"""


# ------------------------------------------------------------------ helpers
def fill(template, **kw):
    for key, val in kw.items():
        template = template.replace(f"@{key}@", str(val))
    return template


def find_lmp():
    for name in ("lmp", "lmp_serial", "lmp_mpi", "lmp_win_no-mpi", "lmp.exe"):
        path = shutil.which(name)
        if path:
            return path
    sys.exit("LAMMPS executable not found. Open a terminal and check "
             "`lmp -h`; if it has another name, add it to find_lmp().")


def run_lammps(lmp, workdir, name, script):
    inp, log = workdir / f"{name}.in", workdir / f"{name}.log"
    inp.write_text(script)
    try:
        subprocess.run([lmp, "-in", inp.name, "-log", log.name, "-screen", "none"],
                       cwd=workdir, check=True)
    except subprocess.CalledProcessError:
        sys.exit(f"LAMMPS failed on '{name}'. Read the end of {log} for the error.")
    results = {}
    for line in log.read_text().splitlines():
        if line.startswith("RESULT "):
            _, key, val = line.split()
            results[key] = float(val)
    return results


def vrh(C11, C12, C44):
    B = (C11 + 2 * C12) / 3
    Gv = (C11 - C12 + 3 * C44) / 5
    Gr = 5 * C44 * (C11 - C12) / (4 * C44 + 3 * (C11 - C12))
    G = (Gv + Gr) / 2
    E = 9 * B * G / (3 * B + G)
    nu = (3 * B - 2 * G) / (2 * (3 * B + G))
    E100 = (C11 - C12) * (C11 + 2 * C12) / (C11 + C12)
    return dict(B=B, G=G, E=E, nu=nu, E100=E100)


# --------------------------------------------------------------------- main
def main(mat):
    m = MATERIALS[mat]
    lmp = find_lmp()
    work = OUT_DIR / f"validation_{mat}"
    work.mkdir(parents=True, exist_ok=True)

    pot_src = POT_DIR / m["potfile"]
    if not pot_src.exists():
        sys.exit(f"Potential file not found: {pot_src}")
    shutil.copy(pot_src, work / m["potfile"])

    common = dict(LAT=m["lat"], A0=m["a0"], N=m["nrep"], MASS=m["mass"],
                  PSTYLE=m["pstyle"], POT=m["potfile"], ELEM=m["elem"])

    print("1/4 relaxing perfect crystal ...")
    rel = run_lammps(lmp, work, "relax", fill(RELAX, **common))
    box_len = rel["a0"] * m["nrep"]

    print("2/4 elastic constants (4 small-strain runs) ...")
    stress = {}  # (mode, sign) -> stress components in GPa  (sigma = -P, 1 bar = 1e-4 GPa)
    for mode in ("xx", "xy"):
        for sign in (+1, -1):
            if mode == "xx":
                deform = f"change_box all x scale {1 + sign * EPS} remap"
            else:
                deform = f"change_box all xy delta {sign * EPS * box_len} remap units box"
            tag = f"elastic_{mode}_{'p' if sign > 0 else 'm'}"
            out = run_lammps(lmp, work, tag, fill(ELASTIC, DEFORM=deform, **common))
            stress[(mode, sign)] = {k: -v * 1e-4 for k, v in out.items()}

    C11 = (stress[("xx", 1)]["pxx"] - stress[("xx", -1)]["pxx"]) / (2 * EPS)
    C12 = (stress[("xx", 1)]["pyy"] - stress[("xx", -1)]["pyy"]) / (2 * EPS)
    C44 = (stress[("xy", 1)]["pxy"] - stress[("xy", -1)]["pxy"]) / (2 * EPS)

    print("3/4 vacancy formation energy ...")
    vac = run_lammps(lmp, work, "vacancy", fill(VACANCY, **common))

    print("4/4 post-processing ...")
    result = dict(material=mat, potential=m["potfile"], natoms=int(rel["natoms"]),
                  a0=rel["a0"], ecoh=rel["ecoh"], C11=C11, C12=C12, C44=C44,
                  evac=vac["evac"], **vrh(C11, C12, C44))
    (work / "validation.json").write_text(json.dumps(result, indent=2))

    ref = m["ref"]
    print(f"\n=== {mat} validation ({m['potfile']}, {result['natoms']} atoms) ===")
    print(f"{'property':<22}{'simulated':>12}{'reference':>12}")
    rows = [("a0 (A)", result["a0"], ref["a0"]),
            ("Ecoh (eV/atom)", result["ecoh"], ref["ecoh"]),
            ("C11 (GPa)", C11, ref["C11"]),
            ("C12 (GPa)", C12, ref["C12"]),
            ("C44 (GPa)", C44, ref["C44"]),
            ("E_vac (eV)", result["evac"], ref["evac"])]
    for name, sim, r in rows:
        print(f"{name:<22}{sim:>12.3f}{r:>12.3f}")
    print(f"{'B (GPa, VRH)':<22}{result['B']:>12.2f}")
    print(f"{'G (GPa, VRH)':<22}{result['G']:>12.2f}")
    print(f"{'E (GPa, VRH)':<22}{result['E']:>12.2f}")
    print(f"{'E[100] (GPa)':<22}{result['E100']:>12.2f}")
    print(f"{'Poisson ratio':<22}{result['nu']:>12.3f}")
    print(f"\nSaved: {work / 'validation.json'}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Al"
    if name not in MATERIALS:
        sys.exit(f"Unknown material '{name}'. Choose from {list(MATERIALS)}")
    main(name)