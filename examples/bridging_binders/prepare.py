"""Prepare and validate evaluation-only metadata from the adjacent FNP benchmark."""
import argparse
import json
import os
from pathlib import Path
from string import ascii_uppercase

import yaml

from genie3.evaluation.np.residue import RESTYPE_3_TO_1
from genie3.evaluation.utils.parse import parse_fasta

CONFIG = Path(__file__).with_name("evaluate.yaml")
BENCH = Path("../bridging_binders_genie3")


def ca_signature(lines):
    chains = {}
    for line in lines:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            if line[26] != " ":
                raise ValueError("Insertion-coded benchmark residue")
            cid, pos = line[21], int(line[22:26])
            residues = chains.setdefault(cid, {})
            if pos in residues:
                raise ValueError(f"Duplicate Cα for {cid}{pos}")
            residues[pos] = RESTYPE_3_TO_1.get(line[17:20], "X")
    return chains


def relative_signature(residues):
    first = next(iter(residues))
    return [(n - first, aa) for n, aa in residues.items()]


def prepare_problem(problem, out, run, smoke=False):
    key = problem["key"]
    # The benchmark includes alternate conformers. Select blank/A and clear
    # the altloc indicator before building the custom template database.
    source_lines = [line[:16] + " " + line[17:] for line in
                    Path(problem["target_pdb_filepath"]).read_text().splitlines()
                    if line.startswith("ATOM") and line[16] in " A"]
    source = ca_signature(source_lines)
    seqs = {}
    tags = problem["target_chain_and_residues"]
    paths = problem["target_fasta_filepath_by_chain"]
    if len(tags) != len(paths) or len({t[0] for t in tags}) != len(tags):
        raise ValueError(f"{key}: incomplete or duplicate chain declarations")
    for tag, path in zip(tags, paths):
        cid = tag[0]
        fasta = parse_fasta(path)
        if len(fasta) != 1:
            raise ValueError(f"{key}: expected one sequence in {path}")
        seq = next(iter(fasta.values()))
        if any(n < 1 or n > len(seq) or seq[n-1] != aa for n, aa in source[cid].items()):
            raise ValueError(f"{key}: full sequence and source coordinates disagree on {cid}")
        seqs[cid] = seq
    if set(source) != set(seqs):
        raise ValueError(f"{key}: incomplete source sequences")
    pdb_dir = BENCH / "output" / key / "pdbs"
    files = sorted(pdb_dir.glob("*.pdb"))
    if not files:
        raise ValueError(f"{key}: no generated structures")
    mapping = {}
    for path in files:
        with path.open() as f:
            chains = ca_signature(f)
        if list(chains) != list(ascii_uppercase[:1+len(seqs)]):
            raise ValueError(f"{path}: unexpected generated chain order")
        assignment = {}
        for cid, residues in list(chains.items())[1:]:
            matches = [s for s, obs in source.items()
                       if relative_signature(obs) == relative_signature(residues)]
            if len(matches) != 1:
                raise ValueError(f"{path}: ambiguous or absent source identity for {cid}")
            assignment[cid] = matches[0]
        if len(set(assignment.values())) != len(seqs) or (mapping and mapping != assignment):
            raise ValueError(f"{path}: inconsistent target copy assignment")
        mapping = assignment

    canonical = {src: cid for cid, src in mapping.items()}
    fasta = out / "targets" / f"{key}.fasta"
    template = fasta.with_suffix(".pdb")
    hotspots = []
    hotspot_mapping = []
    for label in problem["target_interface_residues"]["hotspot"]:
        src, pos = label[0], int(label[1:])
        if pos not in source[src]:
            raise ValueError(f"{key}: hotspot {label} has no source Cα")
        hotspots.append(f"{canonical[src]}{pos}")
        hotspot_mapping.append(dict(source=label, canonical=hotspots[-1], aa=source[src][pos]))
    metadata = dict(key=key, target_pdb_filepath=str(template), target_fasta_filepath=str(fasta),
                    source_chain_by_target=mapping, target_interface_residues={"hotspot": hotspots},
                    target_chain_and_residues=[f"{c}1-{len(seqs[s])}" for c, s in mapping.items()])
    fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta.write_text(f">{key}\n" + ":".join(seqs[s] for s in mapping.values()) + "\n")
    template.write_text("\n".join(line[:21] + canonical[line[21]] + line[22:] for line in source_lines) + "\nEND\n")
    json_dir = out / "problems"
    json_dir.mkdir(exist_ok=True)
    (json_dir / f"{key}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    link = run / key / "pdbs"
    link.parent.mkdir(parents=True, exist_ok=True)
    target = pdb_dir
    if smoke:
        link.mkdir(exist_ok=True)
        link = link / files[0].name
        target = files[0]
    if not link.is_symlink():
        link.symlink_to(os.path.relpath(target, link.parent))
    if link.resolve() != target.resolve():
        raise ValueError(f"Existing link {link} points at another input")
    return dict(problem=key, checked=len(files), chains={
        cid: dict(source=s, resolved=len(source[s]), full=len(seqs[s])) for cid, s in mapping.items()
    }, hotspots=hotspots, hotspot_mapping=hotspot_mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Stage one backbone of the first problem")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    root = BENCH / "evaluation"
    if args.smoke:
        root = root / "smoke"
    config["paths"] = {"rootdir": str(root / "run"), "dataset": str(root / "dataset")}
    problems = sorted((BENCH / "dataset" / "problems").glob("*.json"))
    if len(problems) != 5:
        raise ValueError("Expected the five local bridging benchmark definitions")
    report = [prepare_problem(json.loads(path.read_text()), root / "dataset", root / "run", args.smoke)
              for path in (problems[:1] if args.smoke else problems)]
    (root / "mappings.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "evaluate.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    for case in report:
        print(case)


if __name__ == "__main__":
    main()
