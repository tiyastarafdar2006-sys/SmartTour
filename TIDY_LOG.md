# Tidy Baseline Log

Project root: `D:\Downloads\SmartTour\SmartTour`

## Step 1: Safety backup

- Created and opened successfully: `D:\Downloads\SmartTour_Jharkhand\SmartTour_BACKUP_2026-11-27.zip`
- Archive entries: 523
- Size: 256,407,474 bytes
- The archive contains the complete project tree before any project files were changed.
- A preliminary archive was also created at `D:\Downloads\SmartTour_BACKUP_2026-11-27.zip` while locating the nested project root. It is outside the project and has not been changed.

## Step 2: Baseline checks (before any move)

All commands ran against an extracted copy of the safety archive at `D:\Downloads\SmartTour_Jharkhand_BASELINE_2026-11-27`. The actual project tree was not used as a build destination.

`make` is not installed/available in this Windows environment. The Makefile recipes were run directly with Python, in their declared order.

| Check | Result | Details |
|---|---|---|
| `make test` recipe | PASS | `python -m pytest -q`: 12 passed, 13 dependency deprecation warnings. |
| `make results` recipe | PASS | All 16 Python commands in the Makefile `results` target completed with exit code 0. |
| `make figures` recipe | PASS | `python src/stp_analysis.py` and `python src/plots.py` completed with exit code 0. |
| Conference PDF | PASS | `python build_conference_pdf.py` completed; output PDF size was 1,668,653 bytes. |
| DOCX build | NOT AVAILABLE | No DOCX build target or DOCX-generation command was found in the Makefile or designated paper builder. The existing latest DOCX was not regenerated. |

### Results-target commands

The following Makefile recipe commands all passed, in order:

1. `python src/audit_data.py`
2. `python src/evaluate_demand.py`
3. `python src/cluster_bootstrap.py`
4. `python src/metric_matrix.py`
5. `python src/variance_provenance.py`
6. `python src/stp_robustness.py`
7. `python src/rank_correlation.py`
8. `python src/weight_robustness_round2.py`
9. `python src/make_tables.py`
10. `python src/source_forensics.py`
11. `python src/duplicates_report.py`
12. `python src/site_only_baseline.py`
13. `python src/stp_analysis.py`
14. `python src/build_tidy_metrics.py`
15. `python src/render_paper.py`
16. `python src/feature_importance.py`

### Output paths produced or rewritten by the baseline

- `BLOCKERS.md`
- `data/processed/all_records.csv`
- `data/processed/original_only.csv`
- `data/processed/original_plus_documented_external.csv`
- `data/processed/provenance_by_site.csv`
- `results/` outputs: `bootstrap_audit.md`, `demand_by_variant.csv`, `duplicates_report.csv`, `duplicates_report.txt`, `evaluation_protocol.json`, `feature_importance.csv`, `footfall_by_site_provenance.csv`, `hyperparameters.csv`, `kmeans_ablation.csv`, `kmeans_cluster_provenance_current.csv`, `kmeans_cluster_sites_current.csv`, `kmeans_cluster_summary_current.csv`, `kmeans_selection_current.csv`, `loso_ci.csv`, `loso_folds_all_records.csv`, `loso_folds_original_only.csv`, `loso_folds_original_plus_documented_external.csv`, `loso_metrics.csv`, `loso_per_site.csv`, `loso_predictions_all_records.csv`, `loso_predictions_original_only.csv`, `loso_predictions_original_plus_documented_external.csv`, `lotso_ci.csv`, `lotso_folds_all_records.csv`, `lotso_folds_original_only.csv`, `lotso_folds_original_plus_documented_external.csv`, `lotso_metrics.csv`, `ltso_ci.csv`, `ltso_metrics.csv`, `ltso_predictions_all_records.csv`, `ltso_predictions_original_only.csv`, `ltso_predictions_original_plus_documented_external.csv`, `main_table.csv`, `main_table.md`, `main_table.tex`, `metric_data_matrix.csv`, `numbers.json`, `provenance_by_site.csv`, `random_split_metrics.csv`, `random_split_predictions.csv`, `site_only_baseline.csv`, `source_data_forensics.csv`, `source_data_forensics.md`, `source_feature_target_correlations.csv`, `stp_actual_vs_predicted_seed0.csv`, `stp_evaluation_metrics.csv`, `stp_rank_robustness.csv`, `stp_sourcefile_correlation_matrix.csv`, `stp_vs_footfall_corr.csv`, `tidy_metrics.csv`, and `variance_decomposition.csv`.
- `CONFERENCE_PAPER_RENDERED.md`
- `figures/fig_sourcefile_correlation_matrix.png`
- `figures/fig_stp_actual_vs_predicted_sourcefile.png`
- `figures/fig_random_split_original_only.png`
- `figures/fig_held_site_original_only.png`
- `figures/fig_stp_vs_footfall.png`
- `figures/footfall_by_site.png`
- `SmartTour_Jharkhand_Final_Submission_Final_Format_Updated.pdf`
- `paper_outputs/figures/conference_framework.png`
- `paper_outputs/figures/conference_random_split_performance.png`
- `paper_outputs/figures/conference_spatial_transfer.png`
- `paper_outputs/figures/conference_stp_vs_footfall.png`

The generators wrote into the isolated copy. Relative to the backup, the copy had changed hashes for the generated PDF, three `paper_stp/__pycache__` files, and these generated result files: `demand_by_variant.csv`, `loso_ci.csv`, all `loso_folds_*`, `loso_metrics.csv`, `loso_per_site.csv`, all `loso_predictions_*`, `lotso_ci.csv`, all `lotso_folds_*`, `lotso_metrics.csv`, `ltso_ci.csv`, `ltso_metrics.csv`, all `ltso_predictions_*`, `main_table.csv`, `main_table.md`, `main_table.tex`, `metric_data_matrix.csv`, `random_split_metrics.csv`, `random_split_predictions.csv`, `stp_evaluation_metrics.csv`, and `tidy_metrics.csv`. No original project files were used as output destinations.

## Status

No files have been moved. No existing project file has been edited. `DEPENDENCIES.txt` and `TIDY_PLAN.md` are being prepared for review; the move step is blocked pending explicit approval of the plan.
