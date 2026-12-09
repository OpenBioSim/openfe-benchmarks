"""SOMD2 ML/MM factory for AIMNet2, for use as 'ml_model: obs/mlmm/aimnet2_model.py:aimnet2'.

The end-state callback isn't passed the ligand's total charge, so it is read from
AIMNET2_CHARGE and must be the same in both end states. AIMNET2_MODEL selects the
model (default "aimnet2").
"""

import os

EV_TO_KJ_PER_MOL = 96.48533212331002


def aimnet2(device):
    import torch
    from aimnet.calculators import AIMNet2Calculator

    if "AIMNET2_CHARGE" not in os.environ:
        raise ValueError("Set AIMNET2_CHARGE to the total charge of the ML molecule.")

    charge = float(os.environ["AIMNET2_CHARGE"])
    calc = AIMNet2Calculator(os.environ.get("AIMNET2_MODEL", "aimnet2"), device=str(device))

    def callback(numbers, charges_mm, xyz_qm, xyz_mm, cell, **kwargs):
        energies = []
        for z, xyz in zip(numbers, xyz_qm):
            # Ghost atoms have atomic number zero.
            real = z > 0
            # Sire's reference energies come from single neutral atoms.
            q = 0.0 if int(real.sum()) == 1 else charge
            out = calc(
                {
                    "coord": xyz[real].float(),
                    "numbers": z[real],
                    "charge": torch.tensor([q], device=xyz.device),
                },
                forces=False,
            )
            energies.append(out["energy"].double().reshape(()))
        return EV_TO_KJ_PER_MOL * torch.stack(energies)

    return callback
