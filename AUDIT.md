# Final Claim Audit

| Claim | numbers.json key | CSV evidence | Status |
|---|---|---|---|
| Primary source-file records = 1,005 | n_primary | source dataset data_origin=original | PASS |
| Primary source-file sites = 5 | n_primary_sites | source dataset Name nunique | PASS |
| Unsupported sites = 5 | n_excluded_sites | provenance_by_site | PASS |
| LOSO Ridge pooled R-squared = 0.094063 | loso_ridge_r2 | loso_ci.csv | PASS |
| LOSO Ridge CI = 0.072834–0.122836 | loso_ridge_ci_lo/hi | loso_ci.csv | PASS |
| LTSO Ridge pooled R-squared = 0.089039 | ltso_ridge_r2 | ltso_ci.csv | PASS |
| LTSO Ridge CI = 0.068119–0.116829 | ltso_ridge_ci_lo/hi | ltso_ci.csv | PASS |
| Original-only eta-squared = 0.0024 | eta2_original | variance_decomposition.csv | PASS |
| All-record Spearman rho = -0.588 | rho/rho_ci_lo/rho_ci_hi | stp_vs_footfall_corr.csv | PASS |
| Random-split Ridge R-squared = 0.088748 | random_ridge_r2 | random_split_metrics.csv | PASS |
| Global mean R-squared = -0.007313 | global_mean_r2 | random_split_metrics.csv | PASS |

The bootstrap unit is held-out site names, documented in `results/bootstrap_audit.md`.
