# Cluster Bootstrap Audit

Resampling unit: held-out destination site names.

For each model and provenance variant, 2,000 draws sample site names with replacement and pool all predictions belonging to the selected sites. R2, MAE, and RMSE are recomputed for each valid draw. Draws with fewer than two distinct sites or fewer than two distinct target values are skipped because R2 is undefined.

For LOSO original-only, n=5 held-out site units gives 5^5=3,125 possible ordered draws. For LOSO all-record, n=10 gives 10^10 possible ordered draws. For LTSO original-only, the held-out units are pairs drawn from five sites (10 unique pairs).
Percentile confidence intervals use the 2.5th and 97.5th percentiles of valid draws.
