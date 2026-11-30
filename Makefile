.PHONY: data results figures test

data:
	python src/audit_data.py

results:
	python src/audit_data.py
	python src/evaluate_demand.py
	python src/cluster_bootstrap.py
	python src/metric_matrix.py
	python src/variance_provenance.py
	python src/stp_robustness.py
	python src/rank_correlation.py
	python src/weight_robustness_round2.py
	python src/make_tables.py
	python src/source_forensics.py
	python src/duplicates_report.py
	python src/site_only_baseline.py
	python src/stp_analysis.py
	python src/build_tidy_metrics.py
	python src/render_paper.py
	python src/feature_importance.py

figures:
	python src/stp_analysis.py
	python src/plots.py

test:
	python -m pytest -q
