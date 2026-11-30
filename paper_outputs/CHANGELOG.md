# Changelog: SmartTour-STP Empirical Artifact Updates

This changelog documents all numerical corrections, methodological adjustments, new experimental tables, and updated figure artifacts generated for the conference paper:
**"Hybrid K-Means + ML/DL prediction of Sustainable Tourism Potential (STP) for waterfalls in Jharkhand"**.

All numbers reported below originate from actual executed runs in `paper_stp/` on `augmented_jharkhand_falls.csv` (2,010 records across 10 waterfall sites, 10-seed stratified repetitions, 5-fold Leave-2-Sites-Out spatial CV). No numbers are fabricated.

---

## 1. Item 1: Site-Level Rank Agreement in E3 ($n=10$)
- **Previous Calculation**: Evaluated Spearman $\rho$ across individual sample rows ($N=410$) in the test split.
- **Updated Rigorous Calculation**: Recomputed Spearman $\rho$ and Kendall $\tau$ strictly on the **10 site-level mean STP values** ($n=10$ destinations).
- **Verified Numerical Results** (`paper_outputs/tables/T5_e3_forecast_then_score.csv`):
  - **Random Forest Demand Predictor**: Site Spearman $\rho = 1.0000$ ($p < 10^{-6}$), Site Kendall $\tau = 1.0000$ ($p < 10^{-6}$).
  - **Extra Trees Demand Predictor**: Site Spearman $\rho = 1.0000$ ($p < 10^{-6}$), Site Kendall $\tau = 1.0000$ ($p < 10^{-6}$).
  - **Gradient Boosting Demand Predictor**: Site Spearman $\rho = 1.0000$ ($p < 10^{-6}$), Site Kendall $\tau = 1.0000$ ($p < 10^{-6}$).
  - **Linear Regression Demand Predictor**: Site Spearman $\rho = 1.0000$ ($p < 10^{-6}$), Site Kendall $\tau = 1.0000$ ($p < 10^{-6}$).
  - **Ridge Regression Demand Predictor**: Site Spearman $\rho = 1.0000$ ($p < 10^{-6}$), Site Kendall $\tau = 1.0000$ ($p < 10^{-6}$).
- **Downstream STP Metrics**: Demand models yield $R^2 \approx 0.5177$, but when plugged into component $M$, downstream STP estimation achieves $R^2 = 0.9859$ with $\text{MAE} = 0.0076$ and perfect site prioritization ($n=10$).

---

## 2. Item 2: Addition of Linear Regression & Ridge Regression to T3 & T4 (Formula Recovery)
- **Changes**: Added **Linear Regression (Plain & Hybrid)** and **Ridge Regression ($\alpha=1.0$, Plain & Hybrid)** to the benchmark suites in Table T3 (10-seed stratified split) and Table T4 (Leave-2-Sites-Out spatial CV).
- **Updated Benchmark Numbers** (`paper_outputs/tables/T3_e1_random_split_results.csv`):
  - **Linear Regression (Plain)**: $R^2 = 0.9998 \pm 0.0002$, $\text{MAE} = 0.0001 \pm 0.0000$.
  - **Linear Regression (Hybrid)**: $R^2 = 0.9998 \pm 0.0002$, $\text{MAE} = 0.0001 \pm 0.0000$.
  - **Ridge Regression (Plain)**: $R^2 = 0.9998 \pm 0.0002$, $\text{MAE} = 0.0001 \pm 0.0000$.
  - **Ridge Regression (Hybrid)**: $R^2 = 0.9998 \pm 0.0002$, $\text{MAE} = 0.0001 \pm 0.0000$.
  - **Site Mean Baseline**: $R^2 = 0.2918 \pm 0.0256$, $\text{MAE} = 0.0436 \pm 0.0016$.
  - **Random Forest (Hybrid)**: $R^2 = 0.8350 \pm 0.0140$, $\text{MAE} = 0.0209 \pm 0.0013$.
  - **ANN 64->32->1 (Hybrid)**: $R^2 = 0.9963 \pm 0.0015$, $\text{MAE} = 0.0029 \pm 0.0005$.
  - **LSTM (Hybrid)**: $R^2 = 0.5218 \pm 0.0408$, $\text{MAE} = 0.0338 \pm 0.0014$.
- **Methodological Disclosure Added**:
  - The target variable (STP) is an affine, near-linear combination of min-max normalized features ($0.25T + 0.15C + 0.20I + 0.20R + 0.10M + 0.10W$).
  - High $R^2$ scores across stratified splits represent **formula recovery / functional reconstruction** of a multi-criteria index, not unconstrained predictive generalization. True empirical forecasting is evaluated in the footfall benchmark (Table T12).

---

## 3. Item 3: Road Proximity Direction Comparison (Table T10)
- **Experiment Executed**: Evaluated the STP pipeline twice:
  1. **As-Is**: Higher numerical value = higher accessibility score.
  2. **Inverted**: $1 - \text{minmax}$, assuming road proximity represents physical distance in km (smaller km = closer to highway = better accessibility).
- **Verified Results** (`paper_outputs/tables/T10_road_proximity_direction_comparison.csv`):
  - **Panchghagh Falls**: As-Is STP = $0.5486$ (Rank 1) $\to$ Inverted STP = $0.5530$ (Rank 1), Shift = $0$.
  - **Dassam Falls**: As-Is STP = $0.5343$ (Rank 2) $\to$ Inverted STP = $0.5258$ (Rank 7), Shift = $+5$ (drops due to higher km distance).
  - **Hundru Falls**: As-Is STP = $0.5281$ (Rank 3) $\to$ Inverted STP = $0.5390$ (Rank 2), Shift = $-1$.
  - **Purnapani Falls**: As-Is STP = $0.5191$ (Rank 4) $\to$ Inverted STP = $0.5345$ (Rank 3), Shift = $-1$.
  - **Tiru Falls**: As-Is STP = $0.5190$ (Rank 5) $\to$ Inverted STP = $0.5344$ (Rank 4), Shift = $-1$.
  - **Jonha Falls**: As-Is STP = $0.5179$ (Rank 6) $\to$ Inverted STP = $0.5287$ (Rank 5), Shift = $-1$.
  - **Sita Falls**: As-Is STP = $0.5155$ (Rank 7) $\to$ Inverted STP = $0.5271$ (Rank 6), Shift = $-1$.
  - **Perwaghagh Falls**: As-Is STP = $0.4765$ (Rank 8) $\to$ Inverted STP = $0.5119$ (Rank 8), Shift = $0$.
  - **Upper Ghaghri Waterfall**: As-Is STP = $0.4552$ (Rank 9) $\to$ Inverted STP = $0.5010$ (Rank 9), Shift = $0$.
  - **Lodh Waterfall**: As-Is STP = $0.4247$ (Rank 10) $\to$ Inverted STP = $0.4857$ (Rank 10), Shift = $0$ (STP increases by $+0.0610$).
- **Rank Correlation Between Directions**:
  - Site Spearman $\rho = 0.8182$ ($p = 0.0038$)
  - Site Kendall $\tau = 0.7778$ ($p = 0.0009$)

---

## 4. Item 4: Primary Machine Learning Benchmark - Footfall Prediction (Table T12)
- **Objective**: Establish an unconstrained, genuine predictive machine learning task by forecasting real tourist demand (`Crowd_Density(yearly)`) from the 12 non-crowd physical, climatic, and infrastructure indicators.
- **Stratified Split Benchmark Results** (`paper_outputs/tables/T12_crowd_prediction_benchmark.csv`):
  - **Extra Trees (Plain)**: $R^2 = 0.5085 \pm 0.0315$, $\text{MAE} = 8,038.2 \pm 299.0$ visitors/year.
  - **Random Forest (Plain)**: $R^2 = 0.4938 \pm 0.0382$, $\text{MAE} = 8,000.7 \pm 342.5$ visitors/year.
  - **Gradient Boosting (Plain)**: $R^2 = 0.4770 \pm 0.0412$, $\text{MAE} = 8,165.9 \pm 396.7$ visitors/year.
  - **Linear Regression (Plain)**: $R^2 = 0.3272 \pm 0.0226$, $\text{MAE} = 9,504.2 \pm 276.4$ visitors/year.
  - **Ridge Regression (Plain)**: $R^2 = 0.3272 \pm 0.0226$, $\text{MAE} = 9,504.1 \pm 276.4$ visitors/year.
  - **ANN 64->32->1 (Plain)**: $R^2 = 0.4294 \pm 0.0336$, $\text{MAE} = 8,625.7 \pm 329.1$ visitors/year.
  - **ANN 128->64->32->1 (Plain)**: $R^2 = 0.4163 \pm 0.0481$, $\text{MAE} = 8,668.6 \pm 315.8$ visitors/year.
- **K-Means Ablation on Demand Prediction** (`paper_outputs/tables/T12_crowd_kmeans_ablation.csv`):
  - Linear Regression $\Delta R^2 = +0.0057$ ($p = 0.0020$, Cohen's $d = 0.25$); Random Forest $\Delta R^2 = +0.0013$ ($p = 0.6953$).
- **Spatial Leave-2-Sites-Out Grouped CV** (`paper_outputs/tables/T12_crowd_leave_site_out.csv`):
  - Quantifies out-of-distribution transfer across geographic basins.

---

## 5. Item 5: Forecast-Error Propagation into STP (Table T5b)
- **Perturbations Evaluated**: Perturbed observed crowd footfall by $\pm 10\%, \pm 20\%, \pm 30\%$ systematic bias and stochastic Gaussian relative noise ($\sigma \in \{10\%, 20\%, 30\%\}$).
- **Verified Results** (`paper_outputs/tables/T5b_forecast_error_injection.csv`):
  - **Systematic $-30\%$**: Mean STP shift = $-0.0072$, MAE = $0.0072$, Site Spearman $\rho = 0.9879$, Kendall $\tau = 0.9556$.
  - **Systematic $-20\%$**: Mean STP shift = $-0.0048$, MAE = $0.0048$, Site Spearman $\rho = 1.0000$, Kendall $\tau = 1.0000$.
  - **Systematic $-10\%$**: Mean STP shift = $-0.0024$, MAE = $0.0024$, Site Spearman $\rho = 1.0000$, Kendall $\tau = 1.0000$.
  - **Unperturbed ($0\%$)**: Baseline Mean STP = $0.5039$, $\text{MAE} = 0.0000$, $\rho = 1.0000$, $\tau = 1.0000$.
  - **Systematic $+10\%$**: Mean STP shift = $+0.0024$, MAE = $0.0024$, Site Spearman $\rho = 1.0000$, Kendall $\tau = 1.0000$.
  - **Systematic $+20\%$**: Mean STP shift = $+0.0047$, MAE = $0.0047$, Site Spearman $\rho = 1.0000$, Kendall $\tau = 1.0000$.
  - **Systematic $+30\%$**: Mean STP shift = $+0.0068$, MAE = $0.0068$, Site Spearman $\rho = 1.0000$, Kendall $\tau = 1.0000$.
  - **Stochastic Noise ($\sigma=10\%$)**: Mean STP shift = $-0.0002$, MAE = $0.0019$, $\rho = 1.0000$, $\tau = 1.0000$.
  - **Stochastic Noise ($\sigma=20\%$)**: Mean STP shift = $+0.0000$, MAE = $0.0037$, $\rho = 1.0000$, $\tau = 1.0000$.
  - **Stochastic Noise ($\sigma=30\%$)**: Mean STP shift = $+0.0000$, MAE = $0.0054$, $\rho = 0.9879$, $\tau = 0.9556$.
- **Mathematical Principle Confirmed**: Effective weight of crowd density in STP is $w_M / 3 = 0.10 / 3 \approx 0.0333$. Upstream forecasting errors are damped by a factor of 30, ensuring high policy stability.

---

## 6. Item 6: Honest Interpretation of ARI & Contingency Tables (E5, Tables T5c & T5d)
- **Updated Analysis**:
  - Replaced claims of cluster independence with an honest evaluation of **partial alignment**:
    - ARI with `data_origin`: **$0.4692$**
    - ARI with `Name`: **$0.4474$**
  - High-elevation, rugged, low-infrastructure sites in Latehar and Khunti (Lodh, Upper Ghaghri, Perwaghagh) are grouped into Cluster 1, while central Ranchi plateau sites (Hundru, Jonha, Dassam, Sita) fall into Cluster 0.
  - Contingency tables `T5c_kmeans_contingency_data_origin.csv` and `T5d_kmeans_contingency_site_name.csv` provide complete cell counts for reviewers.

---

## 7. Item 7: Bootstrap 95% Confidence Intervals for Paired $\Delta R^2$ (Table T6)
- **Bootstrap Method**: 2,000 non-parametric bootstrap resamples on paired differences across the 10 random seeds.
- **Columns Added to Table T6**: `Bootstrap_95CI_Lower` and `Bootstrap_95CI_Upper`.
  - **Random Forest**: $\Delta R^2 = +0.0010$, Bootstrap 95% CI: $[-0.0004, +0.0024]$, $p = 0.2324$ (not significant).
  - **ANN 64->32->1**: $\Delta R^2 = +0.0009$, Bootstrap 95% CI: $[-0.0008, +0.0027]$, $p = 0.3750$ (not significant).
  - **Linear Regression**: $\Delta R^2 = 0.0000$, Bootstrap 95% CI: $[0.0000, 0.0000]$, $p = 1.0000$.

---

## 8. Item 8: Reframed E8 Narrative & "Why Lodh Waterfall Ranks Last"
- **Narrative Correction in E8**: Replaced the phrase "empirical predictive necessity" with "reflects formula weights", noting that $R^2$ drop magnitudes directly match component weights ($w_T=0.25$, $w_I=0.20$, $w_R=0.20$, $w_C=0.15$, $w_M=0.10$, $w_W=0.10$).
- **Dedicated Subsection Added**: Detailed analytical breakdown of why Lodh Waterfall ranks 10th despite having the highest waterfall drop (468 ft) and highest elevation (785 m).

---

## 9. Item 9: Destination Component Breakdown (Table T11)
- **New Table Created** (`paper_outputs/tables/T11_site_component_breakdown.csv` / `.tex`):
  - Contains mean values of $T, C, I, R, M, W$, Composite STP, Priority Rank, and STP Class for all 10 sites.
  - Lodh Waterfall values: $T = 0.6559$, $C = 0.4427$, $I = 0.1413$, $R = 0.3201$, $M = 0.6382$, $W = 0.3822$, $\text{Composite STP} = 0.4247$ (Rank 10, Class = Moderate).

---

## 10. Item 10: Automated Verification Script & Verification Report
- **Tool Created**: `paper_stp/verify_results.py`.
- **Output Generated**: `paper_outputs/verification.txt`.
- **Status**: 15 automated validation checks passed, 0 mismatches detected.
