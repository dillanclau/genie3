"""Audit residue labels and coordinates of the 100 archived case 70 PDB exports.

This optional check needs the original baseline exports. The processed archive
already contains its CSV. No sequence or coordinates are written to the CSV.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, Superimposer


def alpha_carbons(path, chain):
    model = PDBParser(QUIET=True).get_structure("pdb", path)[0]
    atoms = [r["CA"] for r in model[chain] if r.id[0] == " " and "CA" in r]
    if len(atoms) != 99:
        raise ValueError(f"{path} chain {chain}: expected 99 resolved residues")
    return atoms


def audit(native, exports):
    # The benchmark holds out chain B. Complexa's original export calls it C.
    ref = alpha_carbons(native, "B")
    seen = set()
    for i in range(100):
        sample = alpha_carbons(exports / f"70_9o5s-b2_{i}.pdb", "C")
        coords = np.array([a.coord for a in sample])
        # Compare backbone shapes without including the target pose in the fit.
        fit = Superimposer()
        fit.set_atoms(ref, sample)
        matches = sum(a.parent.resname == b.parent.resname for a, b in zip(ref, sample))
        key = coords.tobytes()
        yield [i, matches, len(ref), int(key not in seen), round(float(fit.rms), 6)]
        seen.add(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path, help="Benchmark original_pdbs/9o5s.pdb")
    p.add_argument("exports", type=Path, help="Original 70_9o5s-b2 PDB export directory")
    p.add_argument("out", type=Path, help="Output CSV path")
    args = p.parse_args()
    rows = list(audit(args.native, args.exports))
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "matching_labels", "resolved", "new_coordinate_array",
                         "binder_only_rmsd_A"])
        writer.writerows(rows)
    print("Exact label matches, distinct coordinate arrays:",
          sum(r[1] == r[2] for r in rows), sum(r[3] for r in rows))
    print("Binder-only RMSD (min, median, max in angstroms):",
          np.percentile([r[4] for r in rows], [0, 50, 100]))
