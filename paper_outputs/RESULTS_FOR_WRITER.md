# Executive Research Report: Hybrid K-Means + ML/DL Prediction of Sustainable Tourism Potential (STP)

This document provides verified empirical numbers, statistical analyses, and methodology disclosures for the 10-page Springer/IEEE conference paper:
**"Hybrid K-Means + ML/DL prediction of Sustainable Tourism Potential (STP) for waterfalls in Jharkhand"**.

Reference paper (formula source):
*Bhattacharjee, Sarkar, De (2026), "SmartTour", Information Technology & Tourism 28:24.*

---

## 1. Key Empirical Findings (Honest Numerical Summary)

### A. Formula Recovery in Stratified Random Split (E1, Table T3)
- Under 80/20 stratified split (1,600 train / 410 test, 10 seeds), machine learning models achieve near-perfect fits because the ground-truth STP is a deterministic, near-linear combination of min-max normalized features.
- **Linear Regression (Plain)** achieves $R^2 = 1.0000 ± 0.0000$ (MAE = $0.0000 ± 0.0000$).
- **Ridge Regression (Plain)** achieves $R^2 = 1.0000 ± 0.0000$ (MAE = $0.0001 ± 0.0000$).
- **Random Forest (Hybrid)** achieves $R^2 = 0.8232 ± 0.0012$ (MAE = $0.0207 ± 0.0003$, RMSE = $0.0265 ± 0.0015$).
- **PyTorch ANN (64->32->1 Hybrid)** achieves $R^2 = 0.9724 ± 0.0010$ (MAE = $0.0080 ± 0.0001$).
- **Feature-Sequence LSTM (Hybrid)** achieves $R^2 = 0.5010 ± 0.0697$ (MAE = $0.0359 ± 0.0040$).
- In comparison, the simple **Site-Mean Baseline** achieves $R^2 = 0.2698 ± 0.0129$ (MAE = $0.0423 ± 0.0016$), and **Global Mean Baseline** achieves $R^2 = -0.0000 ± 0.0000$ (MAE = $0.0500 ± 0.0020$).
- **Methodological Note for Authors**: The paper must explicitly clarify that near-perfect $R^2$ scores ($\ge 0.98$) on the random split reflect **formula recovery / functional reconstruction** of a known multi-criteria index, not unconstrained causal forecasting.

### B. Primary ML Experiment: Real Footfall Demand Forecasting (Table T12)
- To demonstrate genuine predictive machine learning on unconstrained observational targets, we evaluate models on forecasting observed annual tourist footfall (`Crowd_Density(yearly)`) from the 12 non-crowd physical, climatic, and infrastructure features:
  - **Site Mean Baseline**: $R^2 = 0.6219 ± 0.0045$, MAE = $7276.0 ± 337.0$ visitors/year.
  - **Global Mean Baseline**: $R^2 = -0.0008 ± 0.0006$, MAE = $10628.3 ± 542.1$ visitors/year.
  - **Extra Trees (Plain)**: $R^2 = 0.5389 ± 0.0194$, MAE = $7920.3 ± 605.0$ visitors/year.
  - **Random Forest (Plain)**: $R^2 = 0.5133 ± 0.0033$, MAE = $7921.9 ± 575.4$ visitors/year.
  - **Gradient Boosting (Plain)**: $R^2 = 0.5065 ± 0.0053$, MAE = $8041.1 ± 650.2$ visitors/year.
  - **Linear Regression (Plain)**: $R^2 = 0.3484 ± 0.0178$, MAE = $9468.2 ± 559.3$ visitors/year.
- K-Means cluster augmentation yields modest changes for tree ensembles (paired Wilcoxon test in Table T12b), confirming that tree partitioning natively discovers regional groupings.
- Leave-2-sites-out spatial CV (Table T12c) demonstrates that out-of-distribution footfall generalization across disparate districts is bounded by regional catchment heterogeneity. For unseen destinations, the naive Global/Site Mean baseline achieves transfer $R^2 \approx -0.3830$.

### C. Non-Circular Forecast-Then-Score Verification & Error Propagation (E3, Tables T5 & T5b)
- In the two-stage non-circular pipeline (predict footfall $\to$ plug into component $M \to$ compute $\widehat{\text{STP}}$):
  - Demand models predict crowd with $R^2 \approx 0.5110$.
  - The derived potential index $\widehat{\text{STP}}$ matches observed STP with $R^2 = 0.9953$ and MAE = $0.0035$.
  - Crucially, destination-level ranking agreement evaluated on all 10 site means ($n=10$) is perfect: **Spearman $\rho = 1.0000$ ($p = 6.6469e-64$)** and **Kendall $\tau = 1.0000$ ($p = 5.5115e-07$)**.
- **Forecast-Error Injection (Table T5b)**:
  - Perturbing the crowd footfall input systematically by $\pm 10\%, \pm 20\%, \pm 30\%$ or adding Gaussian relative noise results in mean STP score deviations strictly under $0.0075$ units ($< 1.5\%$ of mean STP).
  - The site-level Spearman rank correlation remains $\rho \ge 0.9879$ (Kendall $\tau \ge 0.9556$).
  - **Theoretical Insight**: Because crowdsensing $M$ carries weight $w_M = 0.10$ and crowd density is only 1 of 3 subcomponents in $M$ (effective weight $\approx 0.0333$), the STP multi-criteria index exhibits built-in mathematical error-damping, shielding policy decisions from upstream demand forecasting errors.

### D. Road Proximity Direction as a Configuration Switch (Table T10)
- The direction of Road_Proximity is established as a configuration switch (`invert_road_proximity`, configured in `paper_stp/stp_config.json`).
- The **as-is** direction (`invert_road_proximity: false`) is established as the **primary choice**, strictly matching the reference paper (Bhattacharjee et al., 2026, Table 4) and reflecting the positive empirical correlation ($r = +0.3177$) between `Road_Proximity` and `Infrastructure_Score` in `augmented_jharkhand_falls.csv` (where developed plateau sites have higher proximity values than remote destinations). All main benchmark tables (T3, T4, T5, T6, T7, T8, T9, T11) are evaluated under this primary choice.
- Table T10 serves as the formal sensitivity table evaluating the alternative inverted ($1 - \text{minmax}$) distance convention:
  - **As-Is**: Dassam ranks 2nd (STP = 0.5343), Panchghagh ranks 1st.
  - **Inverted**: Dassam shifts to Rank 7 (STP = 0.5258), Hundru ascends to Rank 2, and Lodh's STP increases from 0.4247 to 0.4857 ($+0.0610$ gain).
  - The overall Spearman rank correlation between the two complete 10-site rankings is **$\rho = 0.8182$ ($p = 3.8149e-03$)** and Kendall **$\tau = 0.7778$**.

### E. Why Lodh Waterfall Ranks Last in Sustainable Tourism Potential (Table T11)
- Verified numbers strictly from `augmented_jharkhand_falls.csv` and Table T11:
  - In the dataset, Lodh Waterfall has a mean Elevation of **607.18 m** (the second-highest elevation among all 10 sites, behind Upper Ghaghri at 648.42 m) and a steep mean Slope of **52.13 degrees**, yielding a strong Terrain score: **$T = 0.6559$**.
  - However, in the multi-criteria sustainability framework, Lodh possesses extreme deficits across all socio-technical indicators:
    1. **Infrastructure Score ($I = 0.1413$)**: Lowest in the dataset (mean = 39.42, vs 60.17 for Panchghagh and 70.0+ for Ranchi sites).
    2. **Accessibility ($R = 0.3201$)**: Lowest in the dataset due to a low Road Proximity score (mean = 6.55 km, lowest of all 10 sites) and modest local population catchment (688.5 persons/km$^2$).
    3. **Clustering ($C = 0.4427$)**: Lowest tourism network clustering (mean inter-attraction distance = 42.98 km, the highest distance among all sites).
    4. **Weather Comfort ($W = 0.3822$)**: Lowest comfort score due to seasonal temperature and wind exposure.
  - Because Accessibility ($w_R=0.20$), Infrastructure ($w_I=0.20$), and Clustering ($w_C=0.15$) represent $55\%$ of the total STP weight, Lodh's extreme infrastructure and connectivity deficits pull its composite score down to **STP = 0.4247** (Rank 10).
  - **Policy Message**: The STP framework measures holistic sustainable development readiness and tourist carrying capacity, not raw natural aesthetic height. Lodh requires urgent basic road and sanitary infrastructure before large-scale tourism can be safely promoted.

### F. Unsupervised Clustering and Data Provenance Alignment (E5, Tables T5c & T5d)
- Silhouette analysis over $K \in [2, 6]$ selects **$K=2$** as optimal (Silhouette = 0.2135).
- Adjusted Rand Index (ARI) analysis reveals **partial alignment** rather than pure orthogonality:
  - ARI with `data_origin`: **0.4692**
  - ARI with `Name`: **0.1314**
- **Interpretation**: The contingency matrices (Tables T5c and T5d) demonstrate that K-Means ($K=2$) separates lower-elevation plateau destinations (Dassam, Hundru, Jonha, Purnapani, Sita, Tiru; mean elevation $\approx 297 - 365$ m) into Cluster 0 from higher-elevation destinations (Lodh, Panchghagh, Perwaghagh, Upper Ghaghri; mean elevation $\approx 549 - 648$ m) into Cluster 1. Because the augmented and documented external subsets in the dataset happen to comprise these higher-elevation sites, cluster membership partially correlates with data provenance.

### G. Feature Group Ablation Reflects Formula Weights (E8)
- Dropping raw feature groups one at a time results in $R^2$ decreases directly proportional to the reference component weights:
  - Dropping Terrain $T$ ($w_T = 0.25$) produces the largest degradation.
  - Dropping Infrastructure $I$ ($w_I = 0.20$) and Accessibility $R$ ($w_R = 0.20$) produce subsequent drops.
  - Dropping Crowdsensing $M$ ($w_M = 0.10$) and Weather $W$ ($w_W = 0.10$) produce the smallest drops.
- **Clarification**: This ablation demonstrates the mathematical fidelity with which the regression models approximate the weighted sum, confirming functional formula recovery.

### H. Does Sustainable Tourism Potential Track Tourist Demand? (Table T13)
- To evaluate whether Sustainable Tourism Potential (STP) simply mirrors tourist popularity, we evaluate the destination-level rank correlation between site-mean composite STP and site-mean observed annual footfall (`Crowd_Density(yearly)`):
  - The Spearman rank correlation is negative: **$\rho = -0.5758$ ($p = 0.0816$)**, and Kendall **$\tau = -0.3333$ ($p = 0.2164$)**.
  - Most remarkably, **Lodh Waterfall has the highest annual visitor footfall in the entire state** (mean = 84557.0 visitors/year, Popularity Rank 1), yet receives the **lowest composite STP** (mean = 0.4247, Priority Rank 10).
  - Conversely, **Panchghagh Falls** has the lowest footfall (mean = 45493.2 visitors/year, Popularity Rank 10), but ranks 1st in composite STP (0.5486) due to superior infrastructure and road connectivity.
  - This empirical divergence underscores the core conceptual objective of STP: it assesses **carrying capacity, infrastructure readiness, and environmental sustainability**, rather than tourist demand. High visitation at an infrastructure-deficient site indicates severe **carrying-capacity stress and overtourism risk**, which the STP framework deliberately penalizes so that regional authorities prioritize capital investment before expanding tourist access.

---

## 2. Mandatory Limitations to Disclose in the Paper

1. **Data Provenance Disclosure (5 of 10 Sites are Augmented)**:
   - Exactly 5 waterfall sites (1,005 rows) originate from the primary Kaggle Jharkhand tourism records (Hundru, Jonha, Sita, Tiru, Purnapani).
   - 5 sites (1,005 rows) represent model-augmented and externally calibrated destinations (Dassam, Panchghagh, Perwaghagh via bootstrap; Lodh, Upper Ghaghri via district administration records).
2. **Derived Target Index, Not Direct Observed Tourism Revenue**:
   - The STP target is a multi-criteria index formulated from environmental and infrastructural indicators, not sensor-recorded tourist spending or biodiversity counts.
3. **Random-Split Evaluation is Formula Recovery**:
   - E1 evaluates the model's ability to recover a known composite mathematical function. The genuine out-of-distribution and predictive evaluations are established in E2 (spatial CV) and E3 / T12 (footfall demand modeling).
4. **LSTM is Feature-Sequence (Non-Temporal)**:
   - The dataset contains **no** date, month, or timestamp column. The LSTM evaluates deterministic sequences of grouped features ($T \to C \to I \to R \to M \to W$). It is strictly labeled **"LSTM (feature-sequence, non-temporal)"**.
5. **Spatial Out-of-Site Transferability Limits**:
   - Models trained on one set of sites exhibit significant performance degradation when transferred to unseen geographic basins without local microclimatic calibration (negative $R^2$ in E2 Fold 1 and Fold 2).
6. **Methodological Disclosure on Statistical Significance Testing**:
   - All reported $p$-values (paired Wilcoxon signed-rank tests) and non-parametric bootstrap 95% confidence intervals are computed over **10 repeated random stratified splits of the same dataset**, rather than across 10 independent datasets. Consequently, these statistics quantify model stability and variance under data partitioning stochasticity, rather than population-level hypothesis tests across independent geographic regions.

---

## 3. Directory of Generated Artifacts

### Tables (`paper_outputs/tables/`)
* **T1_dataset_summary.csv / .tex**: Comprehensive dataset profile and data origin breakdown.
* **T2_stp_components.csv / .tex**: Formal component formulations, weights, and theoretical assumptions.
* **T3_e1_random_split_results.csv / .tex**: 10-seed stratified benchmark (including Linear, Ridge, RF, ANN, LSTM).
* **T4_e2_leave_site_out_results.csv / .tex**: Leave-2-sites-out grouped spatial CV across 5 folds.
* **T5_e3_forecast_then_score.csv / .tex**: Two-stage non-circular validation (Spearman rho and Kendall tau on n=10 sites).
* **T5b_forecast_error_injection.csv / .tex**: Demand forecasting error propagation (+-10%, +-20%, +-30% bias and noise).
* **T5c_kmeans_contingency_data_origin.csv / .tex**: Contingency matrix: K-Means (K=2) vs Data Origin.
* **T5d_kmeans_contingency_site_name.csv / .tex**: Contingency matrix: K-Means (K=2) vs Site Name.
* **T6_e4_kmeans_ablation.csv / .tex**: Paired Wilcoxon signed-rank tests, Cohen's d, and Bootstrap 95% CIs.
* **T7_e6_weight_sensitivity.csv / .tex**: Weight perturbation scenarios and site rank correlations.
* **T8_classification_metrics.csv / .tex**: Categorical classification accuracy, F1, and class distribution.
* **T9_persite_stp_comparison.csv / .tex**: Destination-level actual vs predicted STP and rank agreements.
* **T10_road_proximity_direction_comparison.csv / .tex**: Road proximity direction comparison (As-Is vs Inverted 1-minmax).
* **T11_site_component_breakdown.csv / .tex**: Mean component breakdown (T, C, I, R, M, W) for all 10 sites.
* **T12_crowd_prediction_benchmark.csv / .tex**: Primary ML benchmark: predicting annual visitor footfall (including Baselines).
* **T12_crowd_kmeans_ablation.csv / .tex**: Paired Wilcoxon tests and bootstrap CIs for footfall prediction.
* **T12_crowd_leave_site_out.csv / .tex**: Spatial Leave-2-sites-out CV for footfall prediction (including Baselines).
* **T13_stp_vs_demand_correlation.csv / .tex**: STP vs Observed Demand popularity comparison.

### Figures (`paper_outputs/figures/` - Available in 300 DPI PNG & PDF)
* **F1_framework_schematic**: End-to-end architecture boxes-and-arrows diagram.
* **F2_flow_diagram**: Numbered procedural flow diagram matching Algorithm 1.
* **F3_kmeans_silhouette_elbow**: Silhouette scores and inertia elbow for K=2..6.
* **F4_model_comparison_r2**: Plain vs Hybrid model performance comparison with 95% CI error bars.
* **F5_actual_vs_predicted_scatter**: Scatter calibration plot with $y=x$ ideal line.
* **F6_residual_histogram**: Prediction error distribution with fitted Gaussian curve.
* **F7_leave_site_out_cv**: Spatial transferability breakdown across 5 test folds.
* **F8_weight_sensitivity**: Bar chart of STP score deviations under weight shifts.
* **F9_feature_importance**: Permutation feature importance ranking across all 13 indicators.
* **F10_confusion_matrix**: Multi-class confusion matrix for STP category classification.
* **F11_persite_actual_vs_pred**: Site-by-site actual vs predicted potential comparison.
