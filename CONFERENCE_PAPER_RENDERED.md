# Sustainable Tourism Potential and Visitor-Demand Analysis for Jharkhand Waterfalls: A Provenance-Aware Study

### Abstract

Waterfall destinations need assessment methods that distinguish visitor popularity from sustainable development readiness. We analyse 1,005 source-file records from five of ten Jharkhand waterfalls; the other five sites have no such records and appear only in sensitivity analyses. The collection method of the source file could not be independently verified. For annual visitor demand, Ridge regression reaches mean R-squared 0.0887 and mean MAE 7,444.3 visitors/year across ten within-site splits, against -0.0073 for the global mean, so gains over baselines are small. Leave-one-site-out evaluation gives pooled R-squared 0.094 (95% CI 0.073-0.123), but site-level footfall variance is only 0.24% of the total, so it cannot demonstrate transfer. As a consistency check, linear regression reproduces the formula-derived Sustainable Tourism Potential (STP) index (mean R-squared 0.9989); this is expected because the index is a deterministic function whose inputs include annual crowd density. Correlations and site rankings are exploratory.

**Keywords:** Sustainable Tourism Potential; waterfall tourism; visitor-demand analysis; composite indicator; source-file provenance; Jharkhand

## 1. Introduction

### 1.1 General

Tourism planning must balance destination appeal with infrastructure, environmental conditions, visitor pressure, and capacity for responsible growth. High visitor numbers are not by themselves evidence that a destination is ready for expansion. Conversely, lower footfall does not necessarily indicate low suitability. This distinction motivates separate treatment of Sustainable Tourism Potential (STP) and visitor-demand estimation.

This study evaluates ten Jharkhand waterfall destinations. The source-file STP and demand analyses use five sites represented by 1,005 source-file records. Five additional sites appear only in the all-record sensitivity or ranking analyses.

The research questions are:

1. How does the prescribed STP calculation behave on source-file records, and how closely can its formula-derived values be reconstructed (RQ1)?
2. How do baseline and regression/tree models compare for STP reconstruction and annual-demand estimation on repeated within-site splits (RQ2)?
3. How do fixed-weight STP rankings relate to recorded popularity, and how robust are they to weights (RQ3)?

### 1.2 Literature review

Composite indicators combine environmental, social, economic, and infrastructure measures into common planning scores [1], [2]. OECD/JRC guidance and uncertainty/sensitivity work show that weights and aggregation choices require explicit treatment [6], [7]. Tourism demand modelling and forecasting has used both statistical and machine-learning approaches [3], [8]. Spatial and grouped validation is important because records from the same destination are not independent [4], [9]. Jovicic’s indicator work provides a sustainability-indicator context [5], but this study does not treat that source as a tourism demand forecasting method.

### 1.3 Research gap

The cited work motivates composite indicators, tourism-demand models, and validation that accounts for grouped records. This project addresses the practical gap between those topics by documenting source-file provenance, specifying the project's six-part STP calculation, and checking how model results behave on repeated within-site splits. The STP check is explicitly limited to reconstruction of a formula-derived index; it does not validate independent sustainability outcomes.

### 1.4 Contribution

The contributions are: (1) a provenance-separated STP and demand analysis; (2) a fully specified six-component STP calculation with an explicit formula-reconstruction check; (3) a feature-correlation view and repeated within-site model comparisons; and (4) a separate STP weight-robustness and rank-correlation analysis.

This paper does not use federated learning or report carbon, waste, or optimization effects without measured operational outcomes.

## 2. Proposed Method

### 2.1 General Framework

#### 2.1.1 Dataset and provenance

The consolidated file contains 2,010 records from ten destinations. It identifies 1,005 source-file records (the five-site source-file-only variant), 603 model-augmented records, and 402 documented-external records. No source-file records are available for Dassam, Lodh, Panchghagh, Perwaghagh, and Upper Ghaghri. The collection method of the source file could not be independently verified. Thus, “source-file records” is used rather than “original observations.”

Predictors are elevation, slope, temperature, humidity, wind speed, population density, attraction score, distance to nearest attraction, road proximity, infrastructure score, social-media activity, and sentiment score. The target, `Crowd_Density(yearly)`, is an annual footfall proxy, not direct ticket or gate counts.

#### 2.1.2 STP calculation

`STP = 0.25 × T + 0.15 × C + 0.20 × I + 0.20 × R + 0.10 × M + 0.10 × W`

The weights follow the SmartTour formulation [1] as implemented in the project study material; they are prescribed, not estimated from data or expert elicitation.

**T (Terrain):** `0.5 × n(Elevation) + 0.5 × (1 - n(Slope))`

**C (Attraction clustering):** `0.5 × (1 - n(Distance_to_Nearest_attraction)) + 0.5 × n(Attraction_Score)`

**I (Infrastructure):** `n(Infrastructure_Score)`

**R (Accessibility):** `0.5 × n(Road_Proximity) + 0.5 × n(Population_Density)`

**M (Crowdsensing):** `(n(Crowd_Density(yearly)) + n(Social_Media_Activity) + n(Sentiment_Score))/3`

**W (Weather comfort):** `(1 - n(abs(Temperature - 25)) + 1 - n(Humidity) + 1 - n(Wind Speed))/3`

For each raw feature, `n(x) = clip((x - min_train)/(max_train - min_train), 0, 1)`. Each component is then min-max scaled using its training-partition range, and the weighted sum is clipped to [0,1]. Constant-valued ranges use a denominator of one. Road proximity uses the as-is direction in the project configuration; the source field's interpretation is not independently verified. The weights (terrain 0.25, attraction clustering 0.15, infrastructure 0.20, accessibility 0.20, crowdsensing 0.10, weather comfort 0.10) are prescribed, not estimated from expert responses.

The crowdsensing component contains the annual crowd-density field. Consequently, predicting this constructed STP score from the same 13 numeric inputs partly recovers the formula using one of its own ingredients. This is a consistency exercise, not a forecast of independently observed sustainability.

#### 2.1.3 Correlation and STP evaluation

The Pearson correlation matrix uses the 13 numeric input fields plus the formula-derived STP score from the 1,005 source-file records. It is descriptive: STP correlations are expected because STP is calculated from these inputs. Correlations among features are not interpreted as causal relationships.

For the STP reconstruction check, each of ten fixed seeds creates an 80/20 split within each of the five source-file sites (approximately 800 training and 205 evaluation records). `STPComputer` fits raw-feature and component normalization on training records only, then derives formula targets for both partitions. A `StandardScaler` is likewise fitted on training predictors only. Global-mean and site-mean baselines, Linear Regression, Ridge, Random Forest, Extra Trees, and Gradient Boosting are compared using R-squared, MAE, and RMSE. The actual-versus-predicted plot shows Linear Regression on seed 0's 205 evaluation records; the summary table reports mean and sample SD across all ten seeds.

#### 2.1.4 Visitor-demand task

The demand task predicts the annual footfall proxy from twelve non-crowd indicators. Comparisons include global-mean and site-mean baselines, linear regression, ridge regression, random forest, extra trees, and gradient boosting. ANN demand models and a K-Means feature-augmentation ablation are not reported because verified demand-benchmark outputs for those comparisons are unavailable. The separate descriptive K-Means clustering analysis is reported in Section 3.3.

#### 2.1.5 Demand evaluation protocol

For each fixed seed 0–9, rows are split within each site into 80% training and 20% evaluation partitions. Predictions for the evaluation rows are scored using R-squared, mean absolute error (MAE), and root mean squared error (RMSE). The paper reports the mean and sample standard deviation of each score across the ten seeds. Because each split contains records from every site in both partitions, this protocol measures performance on held-out records from represented sites; it does not measure performance at a new destination. Model parameters are preset rather than selected using evaluation data.

The global-mean baseline uses the training-fold mean; the site-mean baseline uses training records for the same site. The two-feature Ridge and full Ridge models use standard scaling and alpha=1.0, while Linear Regression uses standard scaling and ordinary least squares. Random Forest and Extra Trees each use 300 trees, `min_samples_leaf=2`, and `random_state=42`; Gradient Boosting uses 200 estimators and `random_state=42`.

#### 2.1.6 Exploratory K-Means clustering

K-Means is used as a separate descriptive analysis, not as a demand predictor. Standardize the twelve non-crowd indicators across all consolidated records, fit K-Means for K=2 through K=6 with `random_state=42` and ten initializations, and select K by the highest silhouette score. Compare the selected cluster assignments with provenance and site labels to describe structure; neither label is used to fit the clusters. This all-record analysis includes source-file, model-augmented, and documented-external records and is not an independent transfer evaluation.

### 2.2 Algorithm

**Algorithm 1: Source-file STP reconstruction and visitor-demand comparison**

```text
Input:
    D: destination records with Name, data_origin, 13 numeric indicators, and annual footfall proxy
    W: fixed STP weights and component definitions from the study material
Output:
    Source-file correlation matrix, STP reconstruction scores and plot,
    annual-demand scores, exploratory clusters, and separate STP rank-robustness summaries

1. Audit data (src/audit_data.py):
      Keep the 1,005 source-file records from five represented sites for
      primary analyses; report provenance categories separately.
2. Build the descriptive Pearson matrix (src/stp_analysis.py):
      Calculate the six STP components and weighted STP from source-file rows.
      Correlate STP and the 13 numeric indicators; do not infer causation.
3. For each seed s = 0,...,9, split each represented site independently:
      For each site separately, permute its row indices and assign 80% to train,
      20% to test; concatenate all site partitions.
4. STP reconstruction (src/stp_analysis.py), for each split:
      Fit raw-feature min/max and STP-component min/max on training rows only.
      Compute formula-derived STP targets for train and test using those ranges.
      Fit StandardScaler on the 13 training predictors; transform test predictors.
      Fit global-mean and site-mean baselines, Linear Regression, Ridge,
      Random Forest, Extra Trees, and Gradient Boosting on training data.
      Predict STP for test rows; calculate R-squared, MAE, and RMSE per seed.
5. Annual demand evaluation (src/evaluate_demand.py):
      Set X to the 12 non-crowd indicators and y to annual crowd density.
      Fit each pre-specified model and baseline using training rows; score the
      combined within-site test rows with R-squared, MAE, and RMSE.
6. Summarize each task's metrics as the mean and sample SD across ten seeds.
      Save seed 0's actual-versus-predicted STP values for the figure.
7. Descriptive K-Means clustering (src/analyze_kmeans.py):
      Standardize the 12 non-crowd indicators across the consolidated records.
      Compare K=2,...,6 by silhouette score, select the maximum, and compare
      cluster membership with provenance and site labels.
8. Separately analyze STP ranking and weight robustness:
      Calculate site mean scores using fixed weights; draw Dirichlet weights at
      concentrations 20 and 50 and apply one-at-a-time +/-20% perturbations.
      Treat rank-footfall associations as descriptive sensitivity results.
9. Export results, figures, and manuscript tables from the saved outputs.
```

**Implementation map.** `src/audit_data.py` validates provenance. `src/stp_analysis.py` calculates the correlation matrix, training-fitted STP targets, model comparisons, and seed-0 plot data. `src/evaluate_demand.py` performs the separate annual-demand model comparison. The site-mean baseline uses training rows for the same site, which are present in both partitions. The STP reconstruction is not an independent sustainability prediction because crowd density is included in both the target formula and model inputs.

### 2.3 Flow Diagram

![Figure 1. Provenance-aware source-file workflow for STP calculation, correlation analysis, and model evaluation.](paper_outputs/figures/conference_framework.png)

**Figure 1.** Source-file records are validated and split within site. The workflow branches to a descriptive correlation matrix, STP formula calculation and reconstruction, and annual-demand model comparison. The all-record STP weight and rank sensitivity analysis is reported separately.

### 2.4 Steps

1. Validate the consolidated records and provenance labels. Use only the 1,005 source-file records from five represented sites for the primary correlation, STP reconstruction, and annual-demand analyses.
2. Create ten fixed-seed, within-site 80/20 splits. This keeps records from each site in both partitions and tests held-out records at represented sites, not performance at new destinations.
3. For each STP split, fit raw-feature and component min-max ranges on training rows only. Apply those ranges, clipping, and the prescribed weights to calculate formula-derived training and evaluation STP scores.
4. Calculate Pearson correlations across the source-file indicators and derived STP. Treat them as descriptive associations; do not infer causal relationships.
5. Fit the stated baselines and regression/tree models on the training partition. For STP reconstruction, use all 13 indicators; for annual demand, use the 12 non-crowd indicators. Compute R-squared, MAE, and RMSE on each evaluation partition.
6. Summarize metrics across the ten seeds and make the seed-0 STP actual-versus-predicted plot. Keep the formula-reconstruction caveat visible because crowd density is both an STP ingredient and an STP model input.
7. Run a separate descriptive K-Means analysis on the standardized twelve non-crowd indicators; compare K=2,...,6 using silhouette score and summarize the selected clusters by provenance and site.
8. Report all-record STP ranking and weight-robustness results separately as sensitivity analyses, with non-source-file provenance identified.

Exact and near-duplicate feature rows were audited within site at tolerances 1e-6 and 1e-3; at 1e-3 the near-duplicate share was 0.00% at every site and overall.

## 3. Result Section

### 3.1 Correlation matrix and STP evaluation

The correlation matrix provides an exploratory view of how the source-file indicators co-vary (Figure 2). The STP column is formula-derived, so its correlations with component inputs are partly built into the index and should not be read as independent evidence of sustainability.

![Figure 2. Pearson correlation matrix for the 13 source-file indicators and formula-derived STP.](figures/fig_sourcefile_correlation_matrix.png)

**Figure 2.** Pearson correlations across 1,005 source-file records. STP is calculated from the displayed input indicators; pairwise associations are descriptive, not causal.

Table 1 reports formula-reconstruction scores across ten within-site splits. Linear and Ridge regression recover the constructed score closely (Linear Regression mean R-squared 0.9989; SD 0.0016). This high score is expected given the deterministic target and overlapping predictors, particularly annual crowd density in the crowdsensing component. It does not show that the model predicts independently observed sustainability. Figure 3 shows the actual and predicted values for the fixed seed-0 evaluation records; its R-squared is 0.9951 for n=205.

| Model / baseline | Mean R-squared (SD) | Mean MAE (SD) | Mean RMSE (SD) |
|---|---:|---:|---:|
| Global Mean Baseline | -0.0034 (0.0031) | 0.0622 (0.0034) | 0.0781 (0.0041) |
| Site Mean Baseline | -0.0027 (0.0045) | 0.0621 (0.0034) | 0.0780 (0.0041) |
| Linear Regression | 0.9989 (0.0016) | 0.0002 (0.0002) | 0.0019 (0.0020) |
| Ridge Regression | 0.9989 (0.0015) | 0.0003 (0.0002) | 0.0019 (0.0020) |
| Random Forest | 0.7742 (0.0141) | 0.0284 (0.0016) | 0.0370 (0.0025) |
| Extra Trees | 0.8081 (0.0206) | 0.0262 (0.0020) | 0.0341 (0.0032) |
| Gradient Boosting | 0.8290 (0.0131) | 0.0248 (0.0012) | 0.0322 (0.0022) |

**Table 1.** STP formula-reconstruction metrics for source-file records, reported as mean (sample SD) across ten fixed seeds. The evaluation set contains records from the same five sites represented in training.

![Figure 3. Actual versus predicted formula-derived STP on the seed-0 source-file evaluation set.](figures/fig_stp_actual_vs_predicted_sourcefile.png)

**Figure 3.** Actual versus predicted STP: Linear Regression formula reconstruction on 205 held-out source-file records from the five represented sites. "Actual" denotes the STP formula output, not measured sustainability ground truth.

### 3.2 Annual visitor-demand prediction

Table 2 compares every evaluated model and baseline. Ridge regression has mean R-squared 0.0887 and mean MAE 7,444.3 visitors/year across ten seeds. These values are averages of per-seed test metrics, not one pooled score.

| Model / baseline | Mean R-squared | SD R-squared | Mean MAE (visitors/year) | Mean RMSE |
|---|---:|---:|---:|---:|
| Global Mean Baseline | -0.0073 | 0.0080 | 7,928.1 | 9,528.8 |
| Site Mean Baseline | -0.0161 | 0.0070 | 7,964.1 | 9,570.2 |
| Two-feature Ridge | 0.0055 | 0.0193 | 7,858.1 | 9,469.3 |
| Linear Regression | 0.0887 | 0.0204 | 7,444.3 | 9,065.0 |
| Ridge Regression | 0.0887 | 0.0204 | 7,444.3 | 9,064.8 |
| Random Forest | 0.0778 | 0.0446 | 7,479.9 | 9,118.7 |
| Extra Trees | 0.0596 | 0.0418 | 7,551.8 | 9,208.5 |
| Gradient Boosting | -0.0031 | 0.0525 | 7,780.7 | 9,508.2 |

**Table 2.** All source-file annual-demand baselines and models. Entries are means across ten fixed seeds; SD is the sample standard deviation of R-squared across seeds. The site-mean baseline is included only for this known-site split.

**Held-site evaluation.** The source-file-only leave-one-site-out (LOSO) table reports pooled R-squared, a bootstrap 95% confidence interval, and mean R-squared across held-out site folds. Between-site variance explains only 0.0024 of footfall variance in source-file records, so held-site and within-site results are nearly equivalent and this test cannot show whether models transfer to new destinations. The interval reflects resampling of the five available sites only.

| Model | Pooled R-squared | Bootstrap 95% CI | Per-fold mean R-squared |
|---|---:|---:|---:|
| Global Mean | -0.0014 | [-0.0048, -0.0003] | -0.0037 |
| Linear | 0.0940 | [0.0728, 0.1228] | 0.0926 |
| Ridge | 0.0941 | [0.0728, 0.1228] | 0.0926 |
| Random Forest | 0.0735 | [0.0369, 0.1045] | 0.0720 |
| Extra Trees | 0.0690 | [0.0304, 0.1063] | 0.0673 |
| Gradient Boosting | -0.0172 | [-0.0403, 0.0051] | -0.0198 |

**Table 3.** Source-file-only held-site results. Confidence intervals are 95% site-bootstrap intervals; per-fold mean R-squared averages the five held-out-site scores.

![Figure 4. Source-file random-split R-squared and MAE across ten seeds.](figures/fig_random_split_original_only.png)

**Figure 4.** Source-file annual-demand random-split R-squared and MAE. Error bars show SD across ten fixed seeds, not a percentile bootstrap interval.

### 3.3 STP rankings and weight robustness

#### 3.3.1 Exploratory K-Means clustering

On the all-record set, K-Means used twelve standardized non-crowd indicators. Among K=2 through K=6, K=2 had the highest silhouette score (0.2049). The selected solution assigns 1,278 records (63.58%) to Cluster 0 and 732 (36.42%) to Cluster 1. Cluster 0 contains 1,003 source-file, 275 model-augmented, and 0 documented-external records; Cluster 1 contains 2 source-file, 328 model-augmented, and 402 documented-external records. The cluster-provenance association is descriptive: these all-record clusters are not independently validated destination types and do not demonstrate improved demand prediction.

Fixed-weight STP ranking is reported only as a sensitivity analysis for all-record data. The all-record Spearman rank correlation is rho -0.5880, 95% CI -0.9620–0.4070. It is not distinguishable from zero at the stated permutation test. The Lodh and Panchghagh contrast uses non-source-file records and is descriptive only.

Table 4 gives all-record site-rank sensitivity under Dirichlet weight draws at concentrations 20 and 50. It reports each site's median rank, 5th–95th percentile rank interval, and probability of ranking first or last.

| Site | Median rank (20) | 5th–95th percentile (20) | P(top-1) (20) | P(bottom-1) (20) | Median rank (50) | 5th–95th percentile (50) | P(top-1) (50) | P(bottom-1) (50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dassam Falls | 2.0000 | 1.0000–9.0000 | 0.3407 | 0.0313 | 2.0000 | 1.0000–5.0000 | 0.2612 | 0.0021 |
| Hundru Falls | 3.0000 | 2.0000–4.0500 | 0.0191 | 0.0000 | 3.0000 | 2.0000–3.0000 | 0.0025 | 0.0000 |
| Jonha Falls | 6.0000 | 4.0000–7.0000 | 0.0000 | 0.0000 | 6.0000 | 4.0000–7.0000 | 0.0000 | 0.0000 |
| Lodh Waterfall | 10.0000 | 5.0000–10.0000 | 0.0002 | 0.8998 | 10.0000 | 10.0000–10.0000 | 0.0000 | 0.9857 |
| Panchghagh Falls | 1.0000 | 1.0000–7.0000 | 0.6368 | 0.0000 | 1.0000 | 1.0000–3.0000 | 0.7363 | 0.0000 |
| Perwaghagh Falls | 8.0000 | 3.0000–8.0000 | 0.0000 | 0.0053 | 8.0000 | 7.0000–8.0000 | 0.0000 | 0.0006 |
| Purnapani Falls | 5.0000 | 3.0000–7.0000 | 0.0000 | 0.0000 | 5.0000 | 4.0000–7.0000 | 0.0000 | 0.0000 |
| Sita Falls | 7.0000 | 4.0000–9.0000 | 0.0000 | 0.0409 | 7.0000 | 5.0000–8.0000 | 0.0000 | 0.0094 |
| Tiru Falls | 5.0000 | 4.0000–8.0000 | 0.0000 | 0.0000 | 4.0000 | 4.0000–6.0000 | 0.0000 | 0.0000 |
| Upper Ghaghri Waterfall | 9.0000 | 2.0000–9.0000 | 0.0032 | 0.0227 | 9.0000 | 8.0000–9.0000 | 0.0000 | 0.0022 |

**Table 4.** All-record STP rank sensitivity by site and Dirichlet concentration. Lower rank numbers indicate higher STP rank.

![Figure 5. All-record STP versus footfall sensitivity with provenance markers.](figures/fig_stp_vs_footfall.png)

**Figure 5.** All-record sensitivity including non-source-file sites. Spearman rho -0.5880, bootstrap 95% CI -0.9620–0.4070.

![Figure 6. K-Means selection by silhouette score and within-cluster sum of squares.](figures/kmeans_selection_current.png)

**Figure 6.** Exploratory K-Means comparison across K=2–6 on all consolidated records, using standardized non-crowd indicators. The selected K maximizes silhouette score.

### 3.4 Discussion

The STP model comparison demonstrates that conventional regressors can recover the prescribed arithmetic from overlapping inputs. The high scores are therefore a check on formula consistency, not independent validation of the index. The annual-demand comparison shows similar performance for Linear Regression and Ridge, with only modest improvements over simple baselines. Because the split places records from each destination in both training and evaluation partitions, these scores describe held-out records from represented sites and do not establish performance at new destinations.

In held-site evaluation, Linear and Ridge regression reach pooled R-squared 0.094 and 0.094, respectively (site-bootstrap 95% CIs 0.073-0.123 and 0.073-0.123), against -0.001 for the global mean; because only 0.24% of footfall variance lies between sites, this does not indicate transfer to new destinations. In the rank sensitivity analysis (Table 4), Lodh is last in 90% (concentration 20) to 99% (concentration 50) of draws and Panchghagh is first in 64% to 74%; Dassam is a competitor for first place (34% and 26%), so the top rank is less stable than the bottom rank.

The all-record rank-correlation result is not statistically distinguishable from zero. Weight robustness may shift ranks for some sites, especially in all-record sensitivity analyses, but it does not change the provenance limitation or convert the descriptive ranking into operational evidence.

### 3.5 Limitations

1. The collection method for the source file has not been independently verified. Half of the consolidated records are model-augmented or documented-external, and five of ten sites have no source-file records.
2. The crowd-density target is a proxy and is not equivalent to ticket sales or independently verified arrivals.
3. STP is predefined and lacks independent sustainability outcomes. Annual crowd density is part of the STP formula and also among the STP reconstruction predictors, so the reconstruction evaluation is not independent outcome validation.
4. Random splits estimate performance on held-out records from known sites and do not demonstrate performance at unseen destinations.
5. Expert-justified weights, ANN demand-model and K-Means feature-augmentation evaluations, and independent field footfall remain unavailable.
6. The held-site (leave-one-site-out) test is weakly informative here, because the five source-file sites differ little in footfall.

## 4. Conclusion and Future Scope

This paper presents a provenance-aware STP calculation and visitor-demand analysis for Jharkhand waterfalls. The source-file STP and demand results cover five sites and 1,005 records. The STP reconstruction check recovers the prescribed score but cannot validate independent sustainability outcomes; annual-demand models show only modest gains over simple baselines. Neither analysis establishes performance at destinations absent from the source-file records.

Future work needs independent observations for unsupported sites and ideally thirty or more destinations, verified footfall, expert-justified weights, and monthly or seasonal observations. A negative-results or student symposium venue is more appropriate than a claim of operational forecasting.

### 4.1 Code and Data Availability

Code, data, result tables, figures, and audits are in the repository. The consolidated input is `augmented_jharkhand_falls.csv`. The dataset licence and provenance of non-source-file records must be checked before redistribution.

## References

1. T. Bhattacharjee, S. Sarkar, and D. De, "SmartTour: Federated learning-based geostatistical approach to privacy-preserving mobile crowdsensing for sustainable tourism," *Information Technology & Tourism*, vol. 28, no. 1, 2026, doi: 10.1007/s40558-026-00364-4.
2. F. Blancas, M. Lozano-Oyola, M. Gonzalez, and R. Caballero, "Sustainable tourism composite indicators: A dynamic evaluation to manage changes in sustainability," *Journal of Sustainable Tourism*, vol. 24, no. 11, pp. 1403-1424, 2016, doi: 10.1080/09669582.2015.1122014.
3. H. Song and G. Li, "Tourism demand modelling and forecasting—A review of recent research," *Tourism Management*, vol. 29, no. 2, pp. 203-220, 2008, doi: 10.1016/j.tourman.2007.07.016.
4. D. R. Roberts, V. Bahn, S. Ciuti, M. S. Boyce, J. Elith, G. Guillera-Arroita, S. Hauenstein, J. J. Lahoz-Monfort, B. Schroder, W. Thuiller, D. I. Warton, B. A. Wintle, F. Hartig, and C. F. Dormann, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913-929, 2017, doi: 10.1111/ecog.02881.
5. D. Jovicic and T. Ilic, "Indicators of sustainable tourism," *Glasnik Srpskog geografskog drustva*, vol. 90, no. 1, pp. 277-305, 2010, doi: 10.2298/gsgd1001277j.
6. M. Nardo, M. Saisana, A. Saltelli, S. Tarantola, A. Hoffmann, and E. Giovannini, *Handbook on Constructing Composite Indicators: Methodology and User Guide*, OECD Publishing, 2008, doi: 10.1787/9789264043466-en.
7. M. Saisana, A. Saltelli, and S. Tarantola, "Uncertainty and sensitivity analysis techniques as tools for the quality assessment of composite indicators," *Journal of the Royal Statistical Society: Series A*, vol. 168, no. 2, pp. 307-323, 2005, doi: 10.1111/j.1467-985X.2005.00350.x.
8. Y. Yang and H. Zhang, "Spatial-temporal forecasting of tourism demand," *Annals of Tourism Research*, vol. 75, pp. 106-119, 2019, doi: 10.1016/j.annals.2018.12.024.
9. H. Meyer et al., "Improving performance of spatio-temporal machine learning models using forward feature selection and target-oriented validation," *Environmental Modelling & Software*, vol. 101, pp. 1-9, 2018, doi: 10.1016/j.envsoft.2017.12.001.

