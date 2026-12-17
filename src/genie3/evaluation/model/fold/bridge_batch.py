"""ColabFold subprocess entry point for audited, query-only binder predictions.

Keep ColabFold's CLI, model runners, ranking, and score serialization. The two
hooks select per-query template hits and record the actual input to prediction.
"""
import hashlib
import json
import sys
from functools import wraps
from importlib.metadata import version
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from string import ascii_uppercase
from unittest.mock import patch

import numpy as np

from genie3.evaluation.utils.parse import parse_fasta


AUDITED_VERSIONS = {"colabfold": "1.6.3", "alphafold-colabfold": "2.3.20"}


# Published 2.3.20 implementation of the same-asym_id distance/direction masks.
MASK_MODULE_SHA256 = "f106384325307440aed91b927461c123941fafd1d99368555471209dfbe1caea"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_templates(sequences, templates, target_sequences, mock_template):
    """ColabFold expands identical sequences from one feature dict per entity."""
    if len(sequences) != len(templates):
        raise ValueError("Template and sequence entity counts differ")
    chosen = []
    for i, (seq, features) in enumerate(zip(sequences, templates)):
        copies = [cid for cid, target in target_sequences.items() if target == seq]
        if i == 0 or len(copies) != 1:
            chosen.append(mock_template(seq))
            continue
        wanted = f"temp_{copies[0]}".encode()
        hits = np.flatnonzero(np.asarray(features["template_domain_names"]) == wanted)
        chosen.append({k: np.asarray(v)[hits] for k, v in features.items()}
                      if hits.size else mock_template(seq))
    return chosen


def inspect_features(features, domain_names):
    """Record tensor-axis order before ColabFold shifts asym_id to zero-based."""
    asym = np.asarray(features["asym_id"])
    aa = np.asarray(features["aatype"])
    msa = np.asarray(features["msa"])
    mask = np.asarray(features["msa_mask"], dtype=bool)
    template_mask = np.asarray(features["template_all_atom_mask"])
    chains = []
    for value in dict.fromkeys(asym.tolist()):
        indices = np.flatnonzero(asym == value)
        if value - asym[0] != len(chains) or not np.array_equal(
            indices, np.arange(indices[0], indices[-1] + 1)
        ):
            raise ValueError("Noncontiguous prediction chain")
        cid = ascii_uppercase[len(chains)]
        chains.append({
            "id": cid, "start": int(indices[0]), "stop": int(indices[-1] + 1),
            "sequence": "".join("ARNDCQEGHILKMFPSTWYVX"[x] for x in aa[indices]),
            "template_hits": domain_names[cid],
            "templated_residues": int(np.any(template_mask[:, indices, 1], axis=0).sum()),
            "templated_atoms": int(np.count_nonzero(template_mask[:, indices, :])),
        })
    return {
        "chains": chains,
        "query_only": bool(np.all(~mask | (msa == aa[None, :]) | (msa == 21))),
        "zero_initial_positions": not np.any(features.get("all_atom_positions", 0)),
    }


def main():
    versions = {package: version(package) for package in AUDITED_VERSIONS}
    if versions != AUDITED_VERSIONS:
        raise RuntimeError(f"Unaudited ColabFold template implementation: {versions}; expected {AUDITED_VERSIONS}")
    mask_hash = digest(find_spec("alphafold.model.modules_multimer").origin)
    if mask_hash != MASK_MODULE_SHA256:
        raise RuntimeError("Installed multimer template embedding differs from the audited release")
    from colabfold import batch

    queries = parse_fasta(sys.argv[1], unique_headers=True)
    targets = next(iter(queries.values())).split(":")[1:]
    if any(seq.split(":")[1:] != targets for seq in queries.values()):
        raise ValueError("Mixed target contexts in one folding batch")
    if len(targets) >= len(ascii_uppercase):
        raise ValueError("This ColabFold chain-pTM format supports at most 26 chains")
    target_sequences = dict(zip(ascii_uppercase[1:], targets))
    build = batch.generate_input_feature
    predict = batch.predict_structure

    @wraps(build)
    def build_features(*args, **kwargs):
        bound = signature(build).bind(*args, **kwargs)
        params = bound.arguments
        seqs = params["query_seqs_unique"]
        msas = params["unpaired_msa"]
        if (params["paired_msa"] is not None or msas is None or len(msas) != len(seqs)
                or any(msa.splitlines()[1:] != [seq] for msa, seq in zip(msas, seqs))):
            raise ValueError("Bridging prediction requires one query-only alignment per entity")
        params["template_features"] = select_templates(
            params["query_seqs_unique"], params["template_features"], target_sequences,
            batch.mk_mock_template,
        )
        return build(*bound.args, **bound.kwargs)

    @wraps(predict)
    def predict_and_record(*args, **kwargs):
        bound = signature(predict).bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        name, out = params["prefix"], Path(params["result_dir"])
        config = json.loads((out / "config.json").read_text())
        hits = json.loads((out / f"{name}_template_domain_names.json").read_text())
        evidence = inspect_features(params["feature_dict"], hits)
        evidence.update({
            "schema": 1, "sample": name, "backend": "subprocess", "versions": versions,
            "settings": config, "template_mask_module_sha256": mask_hash,
            "template_sha256": digest(out / "templates" / "temp.pdb"),
            "ptm_source": "colabfold_extra_ptm" if params["calc_extra_ptm"] else "missing",
        })
        result = predict(*args, **kwargs)
        evidence["artifacts"] = {
            path.name.removeprefix(name + "_"): digest(path)
            for path in map(Path, result["result_files"])
            if path.name.startswith((name + "_scores_", name + "_unrelaxed_"))
        }
        (out / f"{name}_bridging_provenance.json").write_text(json.dumps(evidence))
        return result

    with patch.object(batch, "generate_input_feature", build_features), \
         patch.object(batch, "predict_structure", predict_and_record):
        batch.main()


if __name__ == "__main__":
    main()
