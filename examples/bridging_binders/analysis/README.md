# Multi-Target Binder Design with Genie 3

One binder, two target proteins, five FNPBench problems. The December 17, 2026 snapshot covers 500 split-group Genie 3 outputs, 500 fixed-pose Proteina-Complexa outputs and 303 verified Genie 3 refolds. The other 197 Genie 3 evaluations were incomplete. The two cases derived from 9GNQ share a source structure.

## Reproduce the report on CPU

Download **ML4FG_processed_data.zip** from the data link in the report and extract it. The processed observations, ready-to-use tables and a copy of these scripts are in `ML4FG_processed_data/analysis/`. The benchmark data are distributed separately from GitHub. There is no need to install Genie 3, rerun generation or request a GPU.

For the quickest check, change to the extracted `analysis/` directory and run the following.

```sh
python3 analyze.py
python3 -m unittest -v
```

To use the GitHub copy, change to `examples/bridging_binders/analysis/` in this checkout. Set `ARCHIVE` to the extracted folder. The first command below that invokes Python rebuilds all four analysis inputs from the observations. Alternatively, use the archive's existing `data/` folder directly with `--data`.

```sh
ARCHIVE=/path/to/ML4FG_processed_data/analysis
python3 prepare_tables.py --source "$ARCHIVE/observations"
python3 analyze.py
ML4FG_DATA="$ARCHIVE/data" python3 -m unittest -v
```

The statistical analysis uses Python's standard library. Figure generation uses Matplotlib 3.10, NumPy and Biopython. From the extracted analysis folder, run `python3 figures.py`. From a Git checkout, after running the commands above, run `python3 figures.py --archive "$ARCHIVE/.."`. PDF and PNG files go to `figures/`. The complete tests use the study data. Without the archive, the data-dependent tests are skipped. Use `--help` to change input and output directories.

## Which experiment produced each result?

| Question | Measurement and comparison | Output under `results/` |
|---|---|---|
| How often does a generated binder contact both targets? | Compare two independent ensembles per case at 6, 8 and 10 Å. Include native reference controls. | `baseline.csv`, `baseline_leave_one_pdb_out.csv` |
| Does contact persist after refolding? | Compare each Genie 3 design only with its own verified rank-1 prediction. Track gains and losses. | `paired.csv` |
| Does dual contact imply a confident structure? | Check full-complex self-consistency, binder confidence and both interface errors on the same prediction. | `evaluation.csv`, `data/confidence.csv` |
| Is the less-covered target more informative? | Compare pooled, equal-mean and minimum annotated coverage against dual contact after refolding. | `auc.csv`, `bootstrap.csv`, `bootstrap_by_case.csv`, `leave_one_pdb_out.csv` |

- **Figure 1** uses Bio.PDB to read the original 9GNQ target chains in case 49. The maps show the same Cα distances, with cross-target blocks hidden in the second panel. The adjacent workflow summarizes the separate-group run. No shared-group cohort was generated.
- **Figures 2 and 3** compare generated and refolded contact rates and show individual rank-1 predictions by case. **Figure 4** uses the three archived PyMOL views for case 39, sample 17. **Figure 5** shows the overall AUROC and the case-level minimum-minus-pooled differences. These use paired 95% intervals from the same 5,000 draws. Cases 39 and 70 have only two positives each.
- **Figures 6 and 7** show target displacement by geometry warning and paired interface error. Target 2 displacement after fitting target 1 can include deformation or reflection. Their inputs are `observations/target_pose.csv` and `observations/confidence.csv`. The appendix also draws on the archived completion times and within-case Foldseek cluster counts in `observations/completion.csv` and `observations/foldseek.csv`. These files contain measurements from the original analyses. The plotting script uses a fixed jitter seed of 42 for reproducibility.
- The model change is in `src/genie3/generation/utils/feat_utils.py`, in `create_np_features_from_target_config`. Each logical target has a separate group. The existing pair mask hides template geometry across groups. Input annotations were unchanged. See the five files in `examples/bridging_binders/dataset/problems/` and the generation settings in `examples/bridging_binders/experiment.yaml`.
- The original evaluation is documented in `examples/bridging_binders/README.md`. Each completed design received one ProteinMPNN sequence and one top-ranked ColabFold prediction. The experimental comparison here uses existing measurements. There was no shared-group Genie 3 ablation, no refolded Proteina-Complexa cohort and no reward-guided sampling run.

## Definitions and statistical checks

A qualifying interface has at least three distinct binder residues and three distinct target residues participating in Cα contacts within the cutoff. A bridge has two qualifying interfaces in one structure. The primary cutoff is 8 Å. Target residue indices are restricted to those resolved in the template before and after refolding. The separate 5 Å heavy-atom diagnostic in the archive counts any contact on each full predicted target. Its denominator and definition should be checked before comparing it to other analyses.

The full success rule requires complex Cα self-consistency root-mean-square deviation ≤2.5 Å, binder predicted template modeling score ≥0.80, and minimum predicted aligned error ≤1.5 Å on each target. The smaller of the two directional block minima defines each interface error. Geometric contact alone never counts as full success.

For target i, let kᵢ of nᵢ annotated residues contact the generated binder. The three scores are (k₁+k₂)/(n₁+n₂), the average of k₁/n₁ and k₂/n₂, and their minimum. The outcome is two qualifying interfaces after refolding. The area under the receiver operating characteristic curve (AUROC) compares all positive-negative pairs within a case, gives ties half credit and averages cases equally. A blank AUROC means only one class occurred. At 6 Å this excludes case 70 from the mean. At 8 Å all five cases contribute.

Paired percentile bootstrap intervals use 5,000 draws with seed 1729. Each draw preserves observed counts within case and outcome class and uses the same sampled designs across all three measures. Intervals condition on the observed tasks. Additional checks restrict to the first 50 shards per case, remove designs with either geometry flag, or omit one source structure at a time. The two 9GNQ tasks are always omitted together.

## Full-cohort counts and baseline audit

At 6, 8 and 10 Å the Genie 3 counts are 341, 449 and 470 of 500. The fixed-pose counts are 327, 500 and 500 of 500. Two, five and five of the five native controls qualify at these cutoffs. Filter `results/baseline.csv` to `case=All` for Figure 2A. For Figure 2B, select the five named cases with `subset=all` and `cutoff_A=8` from `results/paired.csv`.

Appendix E uses `observations/case70_audit.csv`. In all 100 case 70 exports, the PDB residue labels match the 99 resolved native labels. The coordinate arrays are distinct. Binder-only Cα RMSD after a proper rigid fit ranges from 0.274 to 0.339 Å with median 0.304 Å. These files cannot establish why the structures are so similar. The leave-one-PDB-out comparison in `results/baseline_leave_one_pdb_out.csv` excludes 9O5S.

The optional audit accepts the native PDB, the original directory of 100 fixed-pose case 70 exports and a destination CSV. It requires NumPy and Biopython. Only the processed CSV and native reference are in the archive.

```sh
python3 audit_case70.py /path/to/9o5s.pdb /path/to/70_9o5s-b2 case70_audit.csv
```

## Checks against the saved snapshot

At 8 Å the generated bridge counts were 449/500 for Genie 3 and 500/500 for Proteina-Complexa. Their pose constraints differ. Of 267 initial bridges among the 303 paired predictions, 68 retained both interfaces, 199 lost at least one and one additional design gained dual contact. There were zero verified successes. The mean AUROCs were 0.665 for pooled coverage, 0.664 for the equal mean and 0.632 for the minimum. The paired difference between minimum and pooled coverage was −0.034 (95% interval −0.088 to 0.024).

The tests check tie handling, single-class outcomes, denominator choices, duplicate detection, paired resampling, reconstruction of the portable inputs and agreement with a direct pairwise calculation of each AUROC.
