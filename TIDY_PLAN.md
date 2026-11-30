# Project Tidy Plan

Project root: `D:\Downloads\SmartTour\SmartTour`

This is a proposal only. No project files have been moved. The backup and isolated-copy baseline checks are recorded in [TIDY_LOG.md](./TIDY_LOG.md); the dependency inventory is in [DEPENDENCIES.txt](./DEPENDENCIES.txt).

## Counts

Counts are files (not directories), after adding the three requested planning/audit files and before any move.

| Category | Files | Action |
|---|---:|---|
| NEEDED | 192 | Stay in place |
| UNNEEDED | 55 | Proposed move only after approval |
| UNSURE | 276 | Stay in place |
| Total | 523 | No files moved |

## NEEDED: 192 files

- 19 project-root files: Makefile, README.md, requirements.txt, requirements_paper.txt, augmented_jharkhand_falls.csv, AUDIT.md, BLOCKERS.md, CHANGELOG_AGENT.md, build_conference_pdf.py, CONFERENCE_PAPER_PLAN_AND_DRAFT.md, CONFERENCE_PAPER_RENDERED.md, the latest updated DOCX/PDF, the three final spec PDFs, and the three requested TIDY_LOG.md / DEPENDENCIES.txt / TIDY_PLAN.md records.
- All 19 `src/*.py` files and all 3 `tests/*.py` files.
- All 4 `data/processed/*` files.
- All 8 `figures/*` files.
- The 51 referenced/generated files in `results/` and all 10 `results/plots/*` files.
- All 72 `paper_outputs/*` files (6 top-level records, 26 figures, and 40 tables). These include direct PDF-builder inputs and supplementary experiment outputs read/written by the paper experiment scripts.
- All 6 `paper_stp/*` source/config files.

The rendered paper contains six figure links, not five: one `paper_outputs/figures/conference_framework.png` and five files in `figures/`. All linked images and all other generated image assets have been kept; none is proposed for moving.

## UNNEEDED: 55 files

Each proposed file is unreferenced by the dependency chain in `DEPENDENCIES.txt`; `referenced by: nothing` means no reference from the current Makefile/test/PDF/paper execution chain was found.

### Superseded paper drafts (5)

- `CONFERENCE_PAPER_DRAFT.pdf` — earlier draft, superseded by the updated final-format submission; referenced by: nothing.
- `SmartTour_Jharkhand_Final_Submission.pdf` — older submission copy, superseded by the updated final-format PDF; referenced by: nothing.
- `SmartTour_Jharkhand_Final_Submission_Final_Format.docx` — older DOCX, superseded by the updated DOCX; referenced by: nothing.
- `SmartTour_Jharkhand_Final_Submission_Final_Format.pdf` — older PDF, superseded by the updated final-format PDF; referenced by: nothing.
- `SmartTour_Jharkhand_Final_Submission_Final_Format_With_KMeans.docx` — earlier DOCX variant, superseded by the updated DOCX; referenced by: nothing.

### Python and pytest caches (24)

- `.pytest_cache/.gitignore` — pytest cache metadata; referenced by: nothing.
- `.pytest_cache/CACHEDIR.TAG` — pytest cache metadata; referenced by: nothing.
- `.pytest_cache/README.md` — pytest cache metadata; referenced by: nothing.
- `.pytest_cache/v/cache/lastfailed` — pytest cache state; referenced by: nothing.
- `.pytest_cache/v/cache/nodeids` — pytest cache state; referenced by: nothing.
- `__pycache__/build_final_workbook.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/dataset_discovery.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/excel_helpers.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/smarttour_sc_pipeline.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/hybrid_models.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/multidataset_engine.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/pipeline_nn.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/run_multidataset_nn.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/train_federated_model.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/visualizations.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `__pycache__/workbook_extender.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `tests/__pycache__/test_consistency.cpython-314-pytest-9.2.0.pyc` — regenerable test bytecode cache; referenced by: nothing.
- `tests/__pycache__/test_fix_spec.cpython-314-pytest-9.2.0.pyc` — regenerable test bytecode cache; referenced by: nothing.
- `tests/__pycache__/test_text_matches_results.cpython-314-pytest-9.2.0.pyc` — regenerable test bytecode cache; referenced by: nothing.
- `paper_stp/__pycache__/models.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `paper_stp/__pycache__/run_paper_experiments.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `paper_stp/__pycache__/stp.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `paper_stp/__pycache__/verify_results.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.
- `paper_stp/__pycache__/__init__.cpython-314.pyc` — regenerable bytecode cache; referenced by: nothing.

### Dated backup copy (26)

All files below are inside a dated duplicate backup folder, not used by the current paper execution chain:

- `backup_before_multidataset_nn_20261008_181109/build_final_workbook.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/build_full_workbook.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/excel_helpers.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/SmartTour_Jharkhand_Final_Results.xlsx` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/smarttour_sc_pipeline.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/hybrid_models.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/README.md` — duplicate backup documentation; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/requirements.txt` — duplicate backup configuration; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/run_all.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/train_federated_model.py` — duplicate backup copy; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/feature_engineering_cv.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/federated_global_model.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/hybrid_model_comparison.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/hyperparameter_cv_results.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_cluster_summary.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_ensemble.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_extra_trees.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_gradient_boosting.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_k_selection_cv.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_linear_regression.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_random_forest.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/kmeans_random_forest_optimized.pkl` — duplicate backup model; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/model_predictions_comparison.csv` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/pipeline_results.pkl` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/pipeline_results_hybrid.pkl` — duplicate backup output; referenced by: nothing.
- `backup_before_multidataset_nn_20261008_181109/models/unseen_site_generalization.csv` — duplicate backup output; referenced by: nothing.

## UNSURE: 276 files

These are not proposed for moving. The reasons below explain why they are retained.

### Repository metadata

- `.git/` — 223 files. Git metadata and object database; moving it could damage repository history or working state.

### Root-level files without a clear final-paper classification (20)

- `added_waterfalls_metadata.csv` — source/provenance data may be useful outside the current paper chain.
- `augmented_sites_metadata.csv` — source/provenance data may be useful outside the current paper chain.
- `build_final_workbook.py` — workbook builder outside the specified paper chain.
- `build_full_workbook.py` — workbook builder outside the specified paper chain.
- `dataset_discovery.py` — discovery utility outside the specified paper chain.
- `excel_helpers.py` — helper for workbook code outside the specified paper chain.
- `SmartTour_Jharkhand_Final_Results.xlsx` — results workbook, not a final paper deliverable.
- `SmartTour_SC_Analysis.xlsx` — analysis workbook, not a final paper deliverable.
- `smarttour_sc_pipeline.py` — separate supply-chain analysis pipeline.
- `hybrid_models.py` — separate model-training pipeline.
- `multidataset_engine.py` — separate multi-dataset pipeline.
- `MULTIDATASET_NN_FINAL_REPORT.md` — separate report whose relationship to the final conference paper is unclear.
- `original_1005_data_records.csv` — original data file not read by the specified paper chain; preserve as possible provenance.
- `pipeline_nn.py` — separate model pipeline.
- `README_FIX_SPEC.md` — supporting project note with unclear relation to final paper.
- `run_all.py` — broader project runner outside the specified paper chain.
- `run_multidataset_nn.py` — broader model runner outside the specified paper chain.
- `train_federated_model.py` — model-training source outside the specified paper chain.
- `visualizations.py` — figure generator for the separate multi-dataset pipeline.
- `workbook_extender.py` — workbook utility outside the specified paper chain.

### Model artifacts (30)

Kept because they are artifacts of separate model and dataset workflows; their status as needed for the final paper is unclear.

- `models/augmented_jharkhand_falls_feature_mapping.json`
- `models/cross_dataset_generalization.csv`
- `models/dataset_classification.csv`
- `models/dataset_inventory.csv`
- `models/dataset_profiles.json`
- `models/feature_engineering_cv.csv`
- `models/federated_global_model.pkl`
- `models/hybrid_model_comparison.csv`
- `models/hyperparameter_cv_results.csv`
- `models/kmeans_cluster_summary.csv`
- `models/kmeans_ensemble.pkl`
- `models/kmeans_extra_trees.pkl`
- `models/kmeans_gradient_boosting.pkl`
- `models/kmeans_k_selection_cv.csv`
- `models/kmeans_linear_regression.pkl`
- `models/kmeans_random_forest.pkl`
- `models/kmeans_random_forest_optimized.pkl`
- `models/missing_dataset_report.txt`
- `models/model_predictions_comparison.csv`
- `models/multidataset_model_comparison.csv`
- `models/pipeline_nn_architecture_comparison.csv`
- `models/pipeline_nn_training_history_waterfall.csv`
- `models/pipeline_nn_waterfall.pt`
- `models/pipeline_results.pkl`
- `models/pipeline_results_hybrid.pkl`
- `models/pipeline_results_nn.pkl`
- `models/supply_chain_model_comparison.csv`
- `models/tourism_schema.json`
- `models/unseen_site_generalization.csv`
- `models/waterfall_k_selection.csv`

### Other uncertain files

- `processed_data/combined_tourism_dataset.csv` — separate processing output; preserve pending confirmation.
- `processed_data/waterfall_standardized.csv` — separate processing output; preserve pending confirmation.
- `results/figure3_bugreport.md` — historical debugging note, not referenced by the current paper execution chain; preserve as potentially useful project documentation.

## Approval gate

No moves have been made. On approval, only the 55 files listed under UNNEEDED will be moved into `_NOT_NEEDED_HOLDING/`, preserving their relative paths. No files in UNSURE will be moved.
