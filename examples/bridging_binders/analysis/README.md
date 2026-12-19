# Multi-Target Binder Design with Genie 3

This project investigates whether Genie 3 can generate a single protein binder that interacts with two target proteins without prescribing their relative poses. I modified Genie 3's target conditioning at inference and extended its evaluation pipeline to assess both binder–target interfaces.

The December 17, 2026 snapshot contains:

- 500 separate-group Genie 3 designs.
- 500 fixed-pose Proteina-Complexa designs.
- 303 completed Genie 3 refolds.

The experiments cover five FNPBench problems derived from four Protein Data Bank (PDB) structures. The remaining 197 Genie 3 evaluations were incomplete due to GPU resource constraints.

## Reproducing the report

Download **ML4FG_processed_data.zip** from the data link in the report and extract it. The processed observations, analysis tables, and scripts are in `ML4FG_processed_data/analysis/`.

The benchmark data are distributed separately from GitHub. Reproducing the analysis does not require installing Genie 3, rerunning generation, or using a GPU.

From the extracted `analysis/` directory, run:

```sh
python3 analyze.py
python3 -m unittest -v
```

Alternatively, to use the GitHub copy, navigate to `examples/bridging_binders/analysis/` and run:

```sh
ARCHIVE=/path/to/ML4FG_processed_data/analysis

python3 prepare_tables.py --source "$ARCHIVE/observations"
python3 analyze.py
ML4FG_DATA="$ARCHIVE/data" python3 -m unittest -v
```

The analysis uses Python's standard library. Figure generation requires Matplotlib 3.10, NumPy, and Biopython.

From the extracted analysis directory:

```sh
python3 figures.py
```

From the GitHub checkout:

```sh
python3 figures.py --archive "$ARCHIVE/.."
```

Figures are saved as PDF and PNG files in `figures/`. Data-dependent tests are skipped when the study data are unavailable. Use `--help` to configure input and output directories.

## Model modifications

The Genie 3 conditioning modification is implemented in:

`src/genie3/generation/utils/feat_utils.py`

Within `create_np_features_from_target_config`, each logical target is assigned a separate conditioning group. The existing pair mask removes inter-target template distances and orientations while retaining intra-target geometry.

This allows Genie 3 to explore different relative target arrangements during generation without retraining. Input interface annotations were unchanged.

The benchmark inputs and generation configuration are available in:

- `examples/bridging_binders/dataset/problems/`
- `examples/bridging_binders/experiment.yaml`

Proteina-Complexa serves as a fixed-pose baseline. Both models received the same target structures, interface annotations, and binder lengths.

## Evaluation pipeline

The extended evaluation pipeline is documented in `examples/bridging_binders/README.md`.

Each evaluated Genie 3 backbone received one sequence generated using the Cα-only ProteinMPNN model. The binder and both targets were subsequently refolded using ColabFold with AlphaFold-Multimer.

Each target received a separate structural template. No binder template or multiple sequence alignment search was used. Evaluation used only the top-ranked prediction.

### Dual contact

A qualifying interface contains at least three distinct binder residues and three distinct target residues participating in Cα contacts within the specified distance cutoff.

A bridge contains qualifying interfaces with both targets.

The primary cutoff is 8 Å, with additional analyses at 6 Å and 10 Å. Target residue indices are restricted to positions resolved in the original templates.

### Structural consistency and confidence

A design passes the bridging evaluation filter when the same prediction satisfies all three criteria:

- Complex Cα self-consistency root-mean-square deviation (scRMSD) ≤ 2.5 Å.
- Binder predicted template modeling score (pTM) ≥ 0.80.
- Minimum predicted aligned error (PAE) ≤ 1.5 Å for each binder–target interface.

The per-target minimum PAE is the smaller of the two directional PAE block minima. Both interfaces must independently satisfy the threshold.

Unlike the original Genie 3 filter, the bridging filter evaluates minimum PAE separately for each target and omits the hotspot coverage requirement.

Dual contact alone does not constitute full evaluation success.

### Target geometry

Relative target displacement is measured by aligning target 1 to its native structure and calculating the Cα RMSD of target 2 without further alignment. This measurement includes relative motion, deformation, and reflection.

Generated structures are screened for two geometry warnings:

- **Mirror-like geometry:** Reflected alignment RMSD below 0.2 Å and proper rotational alignment RMSD above 1 Å.
- **Potential steric clashes:** Inter-target Cα distances below 3 Å.

All generated designs are retained in the primary analysis, including those with geometry warnings.

## Analysis outputs

| Analysis | Description | Output |
|---|---|---|
| Generated dual contact | Genie 3 and Proteina-Complexa comparison at 6, 8, and 10 Å | `results/baseline.csv` |
| Contact retention | Matched comparison before and after Genie 3 refolding | `results/paired.csv` |
| Structural consistency and confidence | Complex scRMSD, binder pTM, and per-target minimum PAE | `results/evaluation.csv`, `data/confidence.csv` |
| Target geometry | Relative displacement, mirror-like geometry, and potential steric clashes | `observations/target_pose.csv` |

### Report figures

- **Figure 1:** Target conditioning distance maps and experimental workflow for case 49.
- **Figure 2:** Generated dual-contact rates and matched contact rates before and after refolding.
- **Figure 3:** Distributions of binder pTM, complex scRMSD, and the larger of the two per-target minimum PAE values.
- **Figure 4:** Generated and refolded structures for case 39, sample 17, using archived PyMOL views.
- **Figure 5:** Relative target displacement and geometry warnings across the five benchmark problems.

## Results

| Metric | Result |
|---|---:|
| Generated Genie 3 bridges at 8 Å | 449/500 |
| Generated Proteina-Complexa bridges at 8 Å | 500/500 |
| Genie 3 designs with geometry warnings | 370/500 |
| Completed Genie 3 refolds | 303/500 |
| Initial bridges among completed refolds | 267/303 |
| Bridges after refolding | 69/303 |
| Initial bridges retaining dual contact | 68/267 |
| Designs passing binder pTM threshold | 93/303 |
| Designs passing the full bridging filter | 0/303 |

Of the 267 initial bridges with completed refolds, 199 lost at least one qualifying interface. One additional design gained dual contact after refolding.

Removing inter-target conditioning allowed Genie 3 to explore different target arrangements, but this modification alone was insufficient to produce reliable bridging binders.

## Experimental limitations

- Only 303 of the 500 Genie 3 designs completed evaluation.
- Proteina-Complexa was evaluated for generated contacts but not refolding performance.
- No shared-group Genie 3 control cohort was generated, so the baseline comparison does not isolate the effect of the conditioning modification.
- Two benchmark problems share the same source PDB structure.
- The evaluation cannot independently distinguish failures in structure generation, sequence design, and refolding.
- Interface-specific structural alignment using iAlign and reward-guided sampling remain future work.
