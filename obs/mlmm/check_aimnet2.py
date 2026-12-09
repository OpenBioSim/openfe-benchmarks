"""Check SOMD2's AIMNet2 factory against direct AIMNet2 calls on the free leg of an edge.

    AIMNET2_CHARGE=1 python obs/mlmm/check_aimnet2.py obs_output/jacs_set/bace/rbfe/CAT-13o~CAT-13f

Reports the ligand's charge in each end state, the energy unit, and, at lambda 0 and
1, the change in the ML energy on moving ligand atoms and the ML forces, each compared
with AIMNet2 on that end state's real atoms.
"""

import os
import sys

import numpy as np
import sire as sr
import torch
import yaml
from aimnet.calculators import AIMNet2Calculator
from openmm import unit
from somd2._utils._ml import prepare_ml_dynamics
from somd2.config import Config
from somd2.runner import Runner

EV_TO_KJ_PER_MOL = 96.48533212331002

edge = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
options = yaml.safe_load(open(os.path.join(here, "aimnet2.yaml")))
options.update(replica_exchange=False, adaptive_repex=False, overwrite=True, timestep="2fs",
               output_directory="check_aimnet2_output", runtime="1ps", checkpoint_frequency="1ps")

system = sr.stream.load(f"{edge}/free_lambda_0.bss")
mol = system["property is_perturbable"].molecules()[0]
for s in "01":
    q = sum(a.property(f"charge{s}").value() for a in mol.atoms())
    print(f"ligand charge in end state {s}: {q:+.3f} (AIMNET2_CHARGE={os.environ.get('AIMNET2_CHARGE')})", flush=True)

calc = AIMNet2Calculator(os.environ.get("AIMNET2_MODEL", "aimnet2"), device="cuda")
h = calc({"coord": torch.zeros(1, 3, device="cuda"), "numbers": torch.tensor([1], device="cuda"),
          "charge": torch.tensor([0.0], device="cuda")})["energy"].item()
print(f"lone H atom energy: {h:.4f} (about -13.6 if eV, -0.50 if hartree)", flush=True)

runner = Runner(system, Config(**options, perturbed_system=f"{edge}/free_lambda_1.bss"))
z = {s: [a.property(f"element{s}").num_protons() for a in mol.atoms()] for s in "01"}

for lam, state in ((0.0, "0"), (1.0, "1")):
    kwargs = {**runner._dynamics_kwargs, "device": 0, "lambda_value": lam}
    s, kwargs = prepare_ml_dynamics(runner._system, kwargs, runner._ml)
    ctx = s.dynamics(**kwargs).context()
    group = next(f.getForceGroup() for f in ctx.getSystem().getForces() if f.getName() == "QMForce")
    idx = [s.atoms().find(a) for a in mol.atoms()]
    real = [i for i, n in enumerate(z[state]) if n > 0]
    numbers = torch.tensor([z[state][i] for i in real], device="cuda")
    charge = torch.tensor([float(os.environ["AIMNET2_CHARGE"])], device="cuda")
    pos0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)

    def ml(pos, forces=False):
        ctx.setPositions(pos * unit.angstrom)
        st = ctx.getState(getEnergy=True, getForces=forces, groups={group})
        e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom) if forces else None
        return e, f

    def direct(pos, forces=False):
        x = torch.tensor(pos[[idx[i] for i in real]], dtype=torch.float32, device="cuda")
        out = calc({"coord": x, "numbers": numbers, "charge": charge}, forces=forces)
        e = out["energy"].item() * EV_TO_KJ_PER_MOL
        f = out["forces"].detach().cpu().numpy() * EV_TO_KJ_PER_MOL if forces else None
        return e, f

    e0, f_ml = ml(pos0, forces=True)
    d0, f_direct = direct(pos0, forces=True)
    df = np.abs(f_ml[[idx[i] for i in real]] - f_direct).max()
    ghosts = [i for i in range(len(idx)) if i not in real]
    f_ghost = np.abs(f_ml[[idx[i] for i in ghosts]]).max() if ghosts else 0.0
    print(f"lambda {lam}: {len(real)} real atoms, {len(ghosts)} ghosts; max |F_somd2 - F_aimnet2| "
          f"{df:.3f} kJ/mol/A (largest force {np.abs(f_direct).max():.1f}); max ML force on ghosts {f_ghost:.3g}", flush=True)
    worst = 0.0
    for i in real[:: max(1, len(real) // 10)]:
        p = pos0.copy()
        p[idx[i], 0] += 0.1
        a, b = ml(p)[0] - e0, direct(p)[0] - d0
        worst = max(worst, abs(a - b))
        print(f"   atom {i:3d} (Z={z[state][i]:2d}) moved 0.1 A: dE somd2 {a:9.3f}, aimnet2 {b:9.3f} kJ/mol", flush=True)
    print(f"lambda {lam}: largest energy mismatch {worst:.3f} kJ/mol", flush=True)
