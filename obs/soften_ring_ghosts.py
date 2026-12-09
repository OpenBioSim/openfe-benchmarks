"""Copy RBFE edges with Ghostly applied and, at ring atoms that are planar in an end
state, the angle terms to that end state's ghosts softened when they expect a
tetrahedral centre. Ghostly keeps these angles for ring bridges, which puckers an
aromatic ring that is mapped onto an aliphatic one.

    python obs/soften_ring_ghosts.py <input root> jacs_set/bace/CAT-13g~CAT-4p ...

Writes <input root>/<group>/<system>/rbfe/<name>_softring, to be run with the
'default_softring' SOMD2 config, which uses these modifications in place of its own.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import sire as sr
from ghostly import modify
from sire.legacy.CAS import Symbol
from sire.legacy.MM import AmberAngle, ThreeAtomFunctions

SUFFIX = "_softring"
# The physical angles around a planar centre sum to 360 degrees.
PLANAR_SUM = math.radians(350)
# Ghost angles at least this far below 120 degrees expect a tetrahedral centre.
TETRAHEDRAL = math.radians(115)


def soften(mol, end, k_soft):
    info = mol.info()
    conn = mol.property("connectivity")
    ghosts = {i for i, a in enumerate(mol.atoms()) if a.property(f"element{end}").symbol() == "Xx"}
    theta = Symbol("theta")
    angles = mol.property(f"angle{end}")
    theta0 = {}
    for p in angles.potentials():
        idx = tuple(info.atom_idx(x).value() for x in (p.atom0(), p.atom1(), p.atom2()))
        theta0[idx] = theta0[idx[::-1]] = AmberAngle(p.function(), theta).theta0()

    centres = set()
    for c in range(mol.num_atoms()):
        if c in ghosts or not conn.in_ring(sr.legacy.Mol.AtomIdx(c)):
            continue
        neighbours = [n.value() for n in conn.connections_to(sr.legacy.Mol.AtomIdx(c))]
        physical = [n for n in neighbours if n not in ghosts]
        attached = [n for n in neighbours if n in ghosts]
        if len(physical) != 3 or not attached:
            continue
        pairs = [(physical[i], c, physical[j]) for i in range(3) for j in range(i + 1, 3)]
        if not all(p in theta0 for p in pairs):
            continue
        if sum(theta0[p] for p in pairs) < PLANAR_SUM:
            continue
        if any(theta0.get((g, c, p), math.pi) < TETRAHEDRAL for g in attached for p in physical):
            centres.add(c)

    new = ThreeAtomFunctions(info)
    softened = []
    for p in angles.potentials():
        i, c, j = (info.atom_idx(x).value() for x in (p.atom0(), p.atom1(), p.atom2()))
        if c in centres and ({i, j} & ghosts) and ({i, j} - ghosts):
            amber = AmberAngle(p.function(), theta)
            new.set(p.atom0(), p.atom1(), p.atom2(), AmberAngle(k_soft, amber.theta0()).to_expression(theta))
            softened.append(f"{i},{c},{j}")
        else:
            new.set(p.atom0(), p.atom1(), p.atom2(), p.function())
    return mol.edit().set_property(f"angle{end}", new).molecule().commit(), softened


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("edges", nargs="+")
    parser.add_argument("--k-soft", type=float, default=5)
    args = parser.parse_args()

    for edge in args.edges:
        group, system, name = edge.split("/")
        src = args.root / group / system / "rbfe" / name
        dst = src.with_name(name + SUFFIX)
        dst.mkdir(exist_ok=True)
        record = {}
        for path in sorted(src.glob("*_lambda_[01].bss")):
            s, _ = modify(sr.stream.load(str(path)))
            mol = s["property is_perturbable"].molecules()[0]
            for end in (0, 1):
                mol, softened = soften(mol, end, args.k_soft)
                record.setdefault(f"lambda_{end}", softened)
            s.update(mol)
            sr.stream.save(s, str(dst / path.name))
        info = json.loads((src / "edge.json").read_text())
        info["softened_ring_ghost_angles"] = {"k_soft": args.k_soft, **record}
        (dst / "edge.json").write_text(json.dumps(info, indent=1))
        for f in src.iterdir():
            if f.is_file() and not f.name.endswith(".bss") and f.name != "edge.json":
                shutil.copy2(f, dst / f.name)
        print(f"{dst}: softened {sum(len(v) for v in record.values())} angle terms {record}")


if __name__ == "__main__":
    main()
