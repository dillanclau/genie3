# Bridging-binder evaluation

For the five-case study, start with the [experiment guide and CPU analysis](analysis/README.md).
It covers generated dual contact, target geometry, matched refolds, structural consistency and interface confidence for the 500 generated Genie 3 designs and 303 verified refolds, with Proteina-Complexa as a fixed-pose generation baseline.
The commands below describe the evaluation workflow. The report analysis uses saved observations and does not require rerunning inference.

The generation and evaluation configurations are [experiment.yaml](experiment.yaml) and [evaluate.yaml](evaluate.yaml), respectively, in `examples/bridging_binders/`.

This example adds a named filter to `genie3 evaluate --reduce`. One result represents one inverse-folded binder sequence in one full multimer prediction. A result succeeds when **rank 001** has a validated chain assignment, verified target-specific template conditioning, complex Cα scRMSD ≤ 2.5 Å, genuine binder pTM ≥ 0.8, and minimum binder–target PAE ≤ 1.5 Å for **every** target. The filter uses values at the precision saved by ColabFold. Its success count is a count of sequences.

## Run the five prepared problems

Run these commands from the Genie3 checkout in the Genie3 environment. The benchmark's existing JSON paths are relative to this working directory. The Python path makes the subprocess and the console script use the same checkout. Mapping needs ProteinMPNN with its Cα weights, ColabFold 1.6.3, alphafold-colabfold 2.3.20, the template search tools and AF-Multimer weights. Reduction uses Foldseek for nonempty success sets. The repository's conventional secondary-structure diagnostic uses mkdssp.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python examples/bridging_binders/prepare.py
genie3 evaluate -c examples/bridging_binders/evaluate.yaml
genie3 evaluate -c examples/bridging_binders/evaluate.yaml --reduce
```

The adapter writes evaluation metadata to `../bridging_binders_genie3/evaluation/dataset`, a mapping report to `evaluation/mappings.json`, and links in `evaluation/run/<problem>/pdbs` to the existing generated backbones. Re-running preparation checks all inputs again. The map stage writes private normalized PDBs. Reduction retains those references under each problem's `evaluation_pdbs/`. To divide the map across N jobs, use the same config and `--num-shards N --shard-id I` for every I from zero through N−1, then reduce once.

The evaluation configuration resolves to one device, ProteinMPNN in `all` mode, one sequence per backbone, binder A redesigned, other chains fixed, temperature 0.1, and the complete target sequences appended in canonical order. Prediction uses the subprocess template backend with `single_sequence`, `--calc-extra-ptm`, five AF2-multimer-v3 models, up to 20 recycles, and the stock multimer ranking (0.8 ipTM + 0.2 pTM). Each receipt records the resolved ColabFold settings, including seed, model order and recycle stopping tolerance. Novelty searching is off.

## Benchmark mapping report

Every one of the 100 backbones per problem was checked. Each generated target matched exactly one source chain by the ordered pairs of residue identity and position relative to the first observed residue. The adapter also checked every source residue against its position in the full FASTA and every hotspot against an observed source Cα. The table gives source → canonical (resolved/full residues). Hotspots use canonical IDs. The machine-readable report also gives each original hotspot label and its one-letter residue identity.

| Problem | First target | Second target | Remapped hotspots |
| --- | --- | --- | --- |
| 39_9isz-b1 | B → B (286/301) | C → C (76/76) | B26, B28, B58, B120, C8, C76 |
| 49_9gnq-b3 | B → B (426/445) | A → C (428/451) | B262, B410, C108, C409, C412, C414 |
| 50_8z0t-b3 | A → B (170/257) | D → C (316/353) | B154, B156, C253, C299, C306, C308 |
| 56_9gnq-b2 | B → B (426/445) | K → C (312/408) | B2, B255, B324, B327, B344, B347 |
| 70_9o5s-b2 | A → B (276/279) | G → C (117/117) | B97, B233, B235, B236, C44, C102 |

Canonical A is the generated binder in all five cases. Each prepared FASTA has the exact problem key as its header and one colon-separated sequence line. The target-only PDB preserves source full-sequence numbering and internal gaps, with canonical chain labels. Preparation selects blank/A alternate locations for these inputs. In particular the alternate Cα in 70_9o5s-b2 counts as one residue.

## Conditioning and provenance

The bridging subprocess uses ColabFold's batch feature builder, multimer prediction, ranking and score writer. A small adapter filters the custom database hits **before** multimer assembly. It gives the binder an empty template and retains only hits identified with the intended target chain on each uniquely assigned target. An absent correct hit yields an empty template for that entity and an unevaluable prediction. This applies even when a homologous chain scored a better hit. A shared target-only PDB and the normal single full-complex prediction are sufficient.

The adapter checks the input alignments before feature packing and inspects the actual post-assembly residue axes, active MSA tokens, template atom masks and initial positions. MSA tensors still contain query, gap and padding rows. Each target must have a nonempty Cα template mask. The binder must have zero template atoms. The pinned AF-Multimer embedding uses equality of `asym_id` to mask both template distance and direction features. The raw target coordinates may share a frame. Their relative pose does not enter through those template features. The subprocess also verifies the installed embedding module's SHA-256 against the audited wheel. There is no generated complex input to the AF initialization path. ProteinMPNN still sees the generated multichain backbone, and whole-complex RMSD still measures consistency with its target arrangement.

In the released wheels, see `colabfold/batch.py` at lines 720–738, 982–994, 1329–1333, 1515–1518 and 1630–1661, and `alphafold/model/modules_multimer.py` at lines 651–657, 903–906 and 938–939. The score writer obtains extra metrics from the live model result with PAE logits and chain axes. A per-sequence receipt binds that run to the ranked PDBs and score JSONs by SHA-256. The receipt assumes a trusted inference environment. [ColabFold 1.6.3 release files](https://pypi.org/project/colabfold/1.6.3/#files) · [AlphaFold-ColabFold 2.3.20 release files](https://pypi.org/project/alphafold-colabfold/2.3.20/#files)

## Reduction and outputs

Paths below are relative to `evaluation/run/<problem>/`.

| Path | Contents |
| --- | --- |
| `structures/input.fasta` | Full inverse-folded queries, including the resample suffix |
| `structures/<sample>/` | Ranked predicted structures, score JSONs and `bridging_provenance.json` |
| `results/info.csv`, `results/log.txt`, `results/v0_success/` | Conventional metrics and v0 filter with its original pooled PAE, strict cutoffs and hotspot rules |
| `results/bridging_success/predictions.csv` | All discovered model outputs, rank, mapped confidence, structural diagnostics, validity and reason |
| `results/bridging_success/evaluations.csv` | One row per expected FASTA sequence, including missing, ambiguous or invalid rank 001 |
| `results/bridging_success/success_info.csv` | Selected rows with `bridging_success=True` |
| `results/bridging_success/successful_complexes/` | Selected full predicted complexes |
| `results/bridging_success/successful_incomplex_binders/` | Only the mapped binder extracted from each successful prediction |
| `results/bridging_success/successful_incomplex_binders_cluster.csv` | Foldseek cluster IDs at TM-score thresholds 0.5, 0.6 and 0.8. Empty successes produce the header. |

`status` in the selected table is `success`, `failed` (valid top prediction outside one or more thresholds), or `unevaluable`. See `bridging_reason`, `bridging_valid`, `complex_scrmsd_pass`, `binder_ptm_pass`, `all_target_interfaces_pass`, `prediction_backend` and `ptm_provenance`. A lower rank or a different resample cannot contribute a passing metric. Columns for unavailable measurements are empty. The CLI reports separate bridging and v0 counts and cluster totals.

| Metric | Definition |
| --- | --- |
| `per_target` (JSON object) | Keyed by canonical target ID. Each entry includes the source and predicted chain IDs and zero-based, half-open PAE bounds. `forward` is the minimum of rows for the binder and columns for that target. `reverse` takes the opposite block. `minimum` is the smaller directional value, and `passes` tests it against 1.5 Å. The selections cover the complete predicted chains, including unresolved template positions. |
| `max_target_min_interface_pae` | Largest bidirectional minimum across the expected targets. No geometric contact mask enters the calculation. |
| `binder_ptm` | The selected prediction's verified extra-pTM score for its mapped binder chain. Historical global or synthesized scores have no bridging pTM value. |
| `complex_scrmsd` | One unweighted least-squares rigid fit over the concatenated matched Cα atoms of the binder and **every** target. Each generated binder Cα matches its inverse-folded ordinal. Target Cα atoms match full-sequence positions validated against the source template. Each residue has equal weight. |
| `per_target[*].pair_scrmsd` | One joint Cα fit for the binder and that target from the same full-complex prediction. |
| `per_target[*].target_aligned_binder_rmsd` | Fit only the predicted target Cα atoms to the generated target, apply that transform to the predicted binder, and measure its Cα RMSD. Fewer than three noncollinear matches in either target gives JSON null and an alignment reason. |
| `predicted_contacts` (JSON object) | For each unordered canonical pair, count distinct inter-chain residue pairs with a predicted heavy-atom distance ≤ 5.0 Å, distinct residues on each side, and the minimum heavy-atom distance in Å. Keys give first/second chain order. All-atom prediction contacts are diagnostic. Generated Cα-only contacts are excluded. |
| `bridging_hotspot_coverage` | Fraction of specified target hotspots hitting a binder heavy atom within 5.0 Å, using the validated target assignment. Empty hotspot lists yield 1.0. Coverage and contacts do not enter bridging success. The hotspot coverage diagnostic is retained for compatibility with the evaluation workflow but is not analyzed in the final report. |

The implementation supports variable target counts up to the upstream per-chain pTM alphabet limit (one binder plus up to 25 targets). It requires complete predicted query sequences and continuous per-chain PAE spans. This adapter requires source full-sequence residue numbering with no insertion codes. For unresolved targets it checks the generated identities and internal gap pattern against the template. ColabFold reuses template features for copies with identical sequences. If distinct copies cannot be verified individually, the bridging result is unevaluable. Verified unique target sequences can be reordered in the prediction.

## Rescore saved predictions

With the prepared dataset and merged raw files in their original problem directory, run only the reducer.

```sh
genie3 evaluate -c examples/bridging_binders/evaluate.yaml --reduce
```

Set `paths.rootdir` in a copy of the config to an existing raw evaluation root when necessary. It must have per-problem `pdbs/`, `structures/input.fasta` and the organized sample directories. Include `evaluation_pdbs/` when map-time chain IDs or numbering differ from the originals. The reducer can also merge completed map shards. A v0-only `results/eval.done` triggers a bridging-only upgrade that preserves the old tables, success files and clusters. The independent `bridging_success/v1.done` marker is published after successful reduction. Existing completed bridging results are cached. To compare a corrected raw input or a new metadata version, use a fresh results root with links to the raw input directories. A partially populated preexisting results directory is preserved and reported.

Historical predictions can yield diagnostic PAE and RMSD when the mapping is unambiguous. A missing receipt, mismatched artifact hash, missing genuine binder pTM, unverified conditioning or missing rank 001 gives an unevaluable result. The streamlined backend's synthesized per-chain values cannot establish bridging success.

## Minimal GPU smoke test

Use the same checkout environment and working directory as above. The smoke config stages **one backbone** of 39_9isz-b1 in a separate run. It retains the production model count, ranking and recycle settings.

```sh
python examples/bridging_binders/prepare.py --smoke
genie3 evaluate -c ../bridging_binders_genie3/evaluation/smoke/evaluate.yaml --verbose
genie3 evaluate -c ../bridging_binders_genie3/evaluation/smoke/evaluate.yaml --reduce
```

Check the one selected row and its receipt. A scientifically valid smoke result can fail the design thresholds.

```sh
python - <<'PY'
import csv, json
from pathlib import Path
root = Path("../bridging_binders_genie3/evaluation/smoke/run/39_9isz-b1")
with (root / "results/bridging_success/evaluations.csv").open() as f:
    row, = csv.DictReader(f)
assert row["rank"] in {"1", "1.0"} and row["bridging_valid"] == "True", row["bridging_reason"]
assert set(json.loads(row["per_target"])) == {"B", "C"}
with (root / "structures" / row["name"] / "bridging_provenance.json").open() as f:
    receipt = json.load(f)
assert receipt["query_only"] and receipt["zero_initial_positions"]
print(row["status"], row["binder_ptm"], row["max_target_min_interface_pae"])
print([(c["id"], c["template_hits"], c["templated_residues"]) for c in receipt["chains"]])
PY
```

CPU regressions run with `python -m unittest discover -s tests -v`. They exercise the actual CLI reduction with synthetic files, the subprocess hooks with mocked prediction, and the Foldseek command/export contract with a test double. The real GPU model, HHsearch and Foldseek binaries require a provisioned inference environment.

During the original local verification, all 29 CPU tests and both configuration validations passed. A repeat preparation produced identical SHA-256 digests for all 500 original backbones, the five original problem definitions, the generation config, and the 15 source template/FASTA files checked. The single-backbone smoke input is prepared. Live inference and binary Foldseek clustering were not run on this host.
