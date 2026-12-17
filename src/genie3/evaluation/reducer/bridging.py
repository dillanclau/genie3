"""Per-prediction metrics for the named bridging filter in BinderReducer."""
import json
from itertools import combinations
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from Bio.PDB import Superimposer
from scipy.spatial import cKDTree

from genie3.evaluation.model.fold.bridge_batch import AUDITED_VERSIONS, MASK_MODULE_SHA256, digest
from genie3.evaluation.np.residue import RESTYPE_3_TO_1
from genie3.evaluation.utils.interface import check_binding_interface
from genie3.evaluation.utils.metric import _get_model
from genie3.evaluation.utils.parse import parse_fasta


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def target_context(problem):
    fasta = parse_fasta(problem["target_fasta_filepath"], unique_headers=True)
    require(list(fasta) == [problem["key"]], "unexpected target FASTA header")
    targets = fasta[problem["key"]].split(":")
    require(all(targets) and len(targets) < len(ascii_uppercase), "invalid target list")
    sequences = dict(zip(ascii_uppercase[1:], targets))
    template = Path(problem["target_pdb_filepath"])
    chains = residues_by_chain(template)
    require(chains.keys() == sequences.keys(), "target-only template chain set mismatch")
    for cid, residues in chains.items():
        for r in residues:
            pos = r.id[1]
            require(1 <= pos <= len(sequences[cid]) and
                    sequences[cid][pos - 1] == letter(r), f"template sequence mismatch on {cid}")
    sources = problem.get("source_chain_by_target", {c: c for c in sequences})
    require(sources.keys() == sequences.keys() and len(set(sources.values())) == len(sources),
            "invalid source chain map")
    return sequences, chains, sources, digest(template), problem.get("target_interface_residues", {}).get("hotspot", [])


def letter(residue):
    return RESTYPE_3_TO_1.get(residue.resname, "X")


def residues_by_chain(path):
    model = _get_model(str(path))
    result = {}
    for chain in model:
        residues = [r for r in chain if r.id[0] == " "]
        require(residues and all("CA" in r and r.id[2] == " " for r in residues),
                f"missing Cα or unsupported residue IDs on {chain.id}")
        require(all(np.isfinite(r["CA"].coord).all() for r in residues),
                f"nonfinite coordinates on {chain.id}")
        result[chain.id] = residues
    return result


def interface_pae(pae, binder, targets):
    values = {}
    for cid, indices in targets.items():
        forward = float(pae[binder, indices].min())
        reverse = float(pae[indices, binder].min())
        minimum = min(forward, reverse)
        values[cid] = dict(forward=forward, reverse=reverse, minimum=minimum,
                           passes=minimum <= 1.5)
    return values, max(v["minimum"] for v in values.values())


def fit(fixed, moving):
    sup = Superimposer()
    sup.set_atoms(fixed, moving)
    return sup


def contacts(first, second):
    """Unique residue pairs, not atom-pair counts, in the predicted structure."""
    def heavy_atoms(residues):
        atoms = [(i, a.coord) for i, r in enumerate(residues) for a in r
                 if a.element not in ("H", "D") and not a.name.startswith("H")]
        indices, coords = zip(*atoms)
        return indices, cKDTree(coords)

    ri, a = heavy_atoms(first)
    rj, b = heavy_atoms(second)
    pairs = {(ri[i], rj[j]) for i, neighbors in enumerate(a.query_ball_tree(b, 5.0))
             for j in neighbors}
    distance = b.query(a.data)[0].min()
    return dict(residue_pairs=len(pairs), residues_first=len({i for i, _ in pairs}),
                residues_second=len({j for _, j in pairs}), min_distance=float(distance))


def geometry(generated, predicted, mapping, template):
    fixed, moving = {}, {}
    for cid, pid in mapping.items():
        gen, pred = generated[cid], predicted[pid]
        if cid == "A":
            require(len(gen) == len(pred) and
                    [r.id[1] - gen[0].id[1] for r in gen] == list(range(len(gen))),
                    "generated binder span differs from inverse-folded sequence")
            indices = range(len(pred))
        else:
            ref = template[cid]
            # The preparation tool uses full-sequence numbering. Sanitization
            # may shift the origin, but must preserve all internal gaps.
            def signature(chain):
                return [(r.id[1] - chain[0].id[1], letter(r)) for r in chain]
            require(signature(gen) == signature(ref), f"generated/template mismatch on {cid}")
            indices = [r.id[1] - 1 for r in ref]
        fixed[cid] = [r["CA"] for r in gen]
        moving[cid] = [pred[i]["CA"] for i in indices]

    whole = fit(sum(fixed.values(), []), sum(moving.values(), [])).rms
    pairs = {}
    for cid in template:
        combined = fit(fixed["A"] + fixed[cid], moving["A"] + moving[cid])
        target_aligned = None
        reason = ""
        coords = [np.stack([a.coord for a in group]) for group in (fixed[cid], moving[cid])]
        if all(np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-5) >= 2 for x in coords):
            rot, tran = fit(fixed[cid], moving[cid]).rotran
            delta = np.array([m.coord @ rot + tran - f.coord
                              for m, f in zip(moving["A"], fixed["A"])])
            target_aligned = float(np.sqrt(np.sum(delta ** 2) / len(delta)))
        else:
            reason = "target fit needs three noncollinear matched Cα atoms"
        pairs[cid] = dict(pair_scrmsd=float(combined.rms), target_aligned_binder_rmsd=target_aligned,
                          alignment_reason=reason, matched_target_ca=len(fixed[cid]),
                          matched_binder_ca=len(fixed["A"]))
    return float(whole), pairs


def score_prediction(info, sequence, context, row):
    targets, template, sources, template_hash, hotspots = context
    parts = sequence.split(":")
    require(parts[0] and parts[1:] == list(targets.values()), "complex FASTA/benchmark mismatch")
    expected = {"A": parts[0], **targets}
    gen = residues_by_chain(info["generation_filepath"])
    pred = residues_by_chain(info["design_filepath"])
    require(gen.keys() == expected.keys(), "missing or unexpected generated chain")
    require(len(pred) == len(expected), "missing or unexpected predicted chain")
    sequences = {cid: "".join(map(letter, residues)) for cid, residues in pred.items()}
    path = Path(info["design_filepath"])
    manifest = path.with_name("bridging_provenance.json")
    evidence = json.loads(manifest.read_text()) if manifest.is_file() else {}
    require(isinstance(evidence, dict), "invalid provenance document")
    row["prediction_backend"] = evidence.get("backend", "unknown")
    row["ptm_provenance"] = "unverified"
    axes = {}
    offset = 0
    # Without a receipt only diagnostic values can be recovered. PDB chains
    # must contain their complete query sequences in prediction order.
    for cid, seq in sequences.items():
        axes[cid] = slice(offset, offset + len(seq))
        offset += len(seq)
    pae = info["pae"]
    require(pae.shape == (offset, offset) and offset == sum(map(len, parts)),
            "PAE dimensions differ from complete prediction")
    require(np.isfinite(pae).all() and np.all(pae >= 0), "invalid PAE")
    records = evidence.get("chains", [])
    if evidence:
        require(len(records) == len(pred), "prediction axis metadata incomplete")
        for rec, (cid, axis) in zip(records, axes.items()):
            require((rec["id"], rec["start"], rec["stop"], rec["sequence"]) ==
                    (cid, axis.start, axis.stop, sequences[cid]), "model/PDB axis mismatch")
    by_id = {r["id"]: r for r in records}
    mapping = {}
    for cid, seq in expected.items():
        candidates = [p for p, s in sequences.items() if s == seq]
        if len(candidates) > 1 and by_id and cid != "A":
            candidates = [p for p in candidates if by_id[p]["template_hits"] == [f"temp_{cid}"]]
        require(len(candidates) == 1, f"missing or ambiguous sequence assignment for {cid}")
        mapping[cid] = candidates[0]
    require(set(mapping.values()) == set(pred), "ambiguous binder or copy")
    binder = mapping["A"]
    row["predicted_binder_chain"] = binder
    values, worst = interface_pae(pae, axes[binder], {c: axes[mapping[c]] for c in targets})
    rms, pair_geometry = geometry(gen, pred, mapping, template)
    require(np.isfinite(rms), "nonfinite complex scRMSD")
    for cid, v in values.items():
        axis = axes[mapping[cid]]
        v.update(source_chain=sources[cid], predicted_chain=mapping[cid],
                 pae_start=axis.start, pae_stop=axis.stop, **pair_geometry[cid])
    row.update(per_target=json.dumps(values, allow_nan=False), max_target_min_interface_pae=worst,
               all_target_interfaces_pass=worst <= 1.5, complex_scrmsd_pass=rms <= 2.5,
               bridging_complex_scrmsd=rms)
    try:
        row["predicted_contacts"] = json.dumps({
            f"{a}-{b}": contacts(pred[mapping[a]], pred[mapping[b]])
            for a, b in combinations(mapping, 2)
        }, allow_nan=False)
    except ValueError as exc:
        row["contact_diagnostic_error"] = str(exc)
    try:
        mapped_hotspots = []
        for label in hotspots:
            cid, index = mapping[label[0]], int(label[1:])
            require(index >= 1, "invalid hotspot index")
            mapped_hotspots.append(f"{cid}{pred[cid][index - 1].id[1]}")
        row["bridging_hotspot_coverage"] = (check_binding_interface(
            str(path), mapped_hotspots, binder_chain=binder)["overall"]["coverage"]
            if mapped_hotspots else 1.0)
    except (KeyError, IndexError, ValueError) as exc:
        row["hotspot_diagnostic_error"] = str(exc)
    verify_provenance(info, row, evidence, by_id, mapping, template_hash)
    row["bridging_valid"] = True
    criteria = ("complex_scrmsd_pass", "binder_ptm_pass", "all_target_interfaces_pass")
    failures = [key for key in criteria if not row[key]]
    row["bridging_criteria_pass"] = not failures
    row["bridging_reason"] = ", ".join(failures)


def verify_provenance(info, row, evidence, by_id, mapping, template_hash):
    binder = mapping["A"]
    require(evidence.get("backend") == "subprocess" and evidence.get("schema") == 1,
            "missing verified subprocess provenance (global or synthetic pTM is ineligible)")
    require(evidence["sample"] == info["name"] and evidence["versions"] == AUDITED_VERSIONS,
            "sample or audited dependency version mismatch")
    require(isinstance(evidence.get("artifacts"), dict), "missing artifact digests")
    for key in ("design_filepath", "info_filepath"):
        artifact = Path(info[key])
        require(evidence["artifacts"].get(artifact.name) == digest(artifact), "artifact digest mismatch")
    conf = evidence["settings"]
    require(conf["calc_extra_ptm"] is True and evidence["ptm_source"] == "colabfold_extra_ptm",
            "missing genuine chain pTM provenance")
    ptms = info.get("per_chain_ptm")
    require(isinstance(ptms, dict) and isinstance(ptms.get(binder), (int, float)) and
            not isinstance(ptms[binder], bool) and 0 <= ptms[binder] <= 1, "invalid binder pTM")
    row.update(ptm_provenance="colabfold_extra_ptm", bridging_binder_ptm=ptms[binder],
               binder_ptm_pass=ptms[binder] >= 0.8)
    require(conf["model_type"] == "alphafold2_multimer_v3" and conf["rank_by"] == "multimer" and
            conf["msa_mode"] == "single_sequence" and conf["use_templates"] is True and
            conf["initial_guess"] is None and evidence["zero_initial_positions"] is True and
            evidence["query_only"] is True, "unverified query-only template protocol")
    require(evidence.get("template_mask_module_sha256") == MASK_MODULE_SHA256,
            "unverified inter-chain template masking")
    require(template_hash == evidence["template_sha256"], "target template digest mismatch")
    require(not by_id[binder]["template_hits"] and by_id[binder]["templated_atoms"] == 0,
            "binder received a template")
    for cid, pid in mapping.items():
        if cid == "A":
            continue
        rec = by_id[pid]
        require(rec["template_hits"] == [f"temp_{cid}"] and rec["templated_residues"] > 0,
                f"missing or incorrect template for {cid}")
