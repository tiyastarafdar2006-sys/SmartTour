# SmartTour Fix-Spec Reproduction

## Environment

Use Python 3.14 on Windows or a compatible Linux environment. Install pinned packages:

```text
python -m pip install -r requirements.txt
```

The paper's primary requirement is the consolidated CSV `augmented_jharkhand_falls.csv`. It must include `data_origin` with only `original`, `model_augmented`, and `documented_external`.

## Run

```text
make data
make results
make test
```

On Windows, GNU Make may not be available. Equivalent commands are:

```text
python src/audit_data.py
python src/evaluate_demand.py
python src/stp_robustness.py
python src/rank_correlation.py
python src/make_tables.py
python src/plot_results.py
python -m pytest -q
```

## Outputs

- `results/provenance_by_site.csv`
- `results/duplicates_report.txt`
- `results/random_split_metrics.csv`
- `results/loso_metrics.csv`
- `results/lotso_metrics.csv`
- `results/stp_rank_robustness.csv`
- `results/stp_vs_footfall_corr.csv`
- `results/main_table.csv`, `main_table.tex`, `main_table.md`
- `figures/`
- `BLOCKERS.md`
- `CHANGELOG_AGENT.md`

## Notes

The original-only variant is primary. All-record and original-plus-documented-external variants are sensitivity analyses. The target is an unverified annual proxy, not independent gate-count data.
