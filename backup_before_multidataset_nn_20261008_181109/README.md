# SmartTour: Sustainable Tourism Supply Chain Design Framework (Jharkhand Network)

SmartTour is an agentic, bi-level computational framework coupling **Federated Machine Learning demand forecasting** with **capacitated supply chain network design**, **deteriorating inventory control (EOQ)**, **reverse logistics waste recovery**, **carbon cap-and-trade regulation**, and **monsoon disruption Sample Average Approximation (SAA) resilience scheduling**.

The predictive ML engine forecasts `Crowd_Density(yearly)`, which acts as an empirical demand signal driving capacitated tourism supply-chain network optimization across the 10-waterfall destination circuit in Jharkhand, India.

---

## 1. Quick Start & Execution Commands

### Prerequisites
Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

### Core Execution Commands

1. **Master Runner (All-in-One Execution & 37 Programmatic Verifications):**
   ```bash
   python run_all.py
   ```
   *Executes dataset validation, ML training (FedAvg), all 8 hybrid & tree ML models (Linear Regression, K-Means + LR, K-Means + RF, Tuned Subspace RF, Extra Trees, Gradient Boosting, Voting Ensemble), hyperparameter grid search, feature engineering ablation, unseen-site spatial validation, 5-site paper reproduction, 10-site supply-chain pipeline, 25-sheet Excel workbook generation, and verifies all 37 automated programmatic checks.*

2. **Hybrid & Advanced Machine Learning Engine:**
   ```bash
   python hybrid_models.py
   ```
   *Executes K-Means cluster analysis ($K=2..5$), domain feature engineering ablation, training-only 5-fold CV hyperparameter search for RF, Extra Trees, and Gradient Boosting, Leave-2-Sites-Out spatial transferability cross-validation, test-set evaluation on the held-out test set ($N=410$), and exports all model artifacts and comparison CSVs.*

3. **Machine Learning & Federated Training Engine (FedAvg Baseline):**
   ```bash
   python train_federated_model.py
   ```
   *Trains Local, Centralized (Ridge & RF), and Federated (FedAvg) models across 4 administrative district clients. Evaluates metrics on held-out test data, saves the model to `models/federated_global_model.pkl`, and verifies reloadable inference.*

4. **Original 5-Site Paper Baseline Validation:**
   ```bash
   python smarttour_sc_pipeline.py --mode validate
   ```
   *(Or `--mode validate --no-excel` to skip workbook generation).*  
   *Reproduces published baseline Table 5, Table 7, Table 8 (optimal $z^* = 0.75$), and Table 10 (carbon switching threshold at Rs 7,500/t) from Bhattacharjee et al. (2026).*

5. **Expanded 10-Site Supply Chain Pipeline (Full Mode):**
   ```bash
   python smarttour_sc_pipeline.py --mode full
   ```
   *(Or `--mode full --no-excel`).*  
   *Loads `augmented_jharkhand_falls.csv` (2,010 records across 10 sites), applies the trained ML models to predict `Crowd_Density(yearly)`, and solves the 10-site network optimization, closed-loop investment sweep, carbon sensitivity, and optional improved-model experiment.*

6. **Comprehensive 25-Sheet Excel Results Workbook:**
   ```bash
   python build_final_workbook.py
   ```
   *Compiles the complete 25-sheet formatted decision workbook (`SmartTour_Jharkhand_Final_Results.xlsx`), preserving all 19 baseline sheets and adding Sheets 20–25 for hybrid ML, clustering, row-level predictions, destination benchmarks, hyperparameter optimization, and unseen-site spatial generalization.*

---

## 2. Target Variable & Feature Definition

### What `Crowd_Density(yearly)` Represents
The regression target variable is strictly:
$$\text{Target} = \text{Crowd\_Density(yearly)}$$
- **Documented Proxy for Visitor Footfall**: This continuous variable serves as an empirical regression proxy for yearly visitor concentration across waterfall destinations.
- **Explicit Terminology**: This target represents annual crowd-density intensity. It must **not** be confused with raw ticket counts, GPS turnstile pings, or daily arrival tallies.
- **Downstream Demand Decoupling**: The downstream supply-chain optimization uses predicted crowd density as an attraction demand signal mapped to an aggregate provincial arrival baseline ($Dbar = 500,000$ visitor-days). The ML target itself is not the 500,000 demand allocation number.

### Predictor Features (12 Physical & Socio-Environmental Variables)
The baseline feature set consists of 12 continuous variables:
1. `Elevation` (meters above sea level)
2. `Slope` (degrees)
3. `Temperature` (mean annual temperature in °C)
4. `Humidity` (relative atmospheric humidity %)
5. `Wind Speed` (km/h)
6. `Population_Density` (inhabitants per sq km)
7. `Attraction_Score` (composite tourism rating 0–1,000)
8. `Distance_to_Nearest_attraction` (km)
9. `Road_Proximity` (distance to major transport corridor in km)
10. `Infrastructure_Score` (civic and visitor facilities rating 0–100)
11. `Social_Media_Activity` (annual social check-ins and geotag volume index)
12. `Sentiment_Score` (visitor review polarity score from -1.0 to +1.0)

---

## 3. Strict Data Split & Leakage Prevention Protocol

Methodological integrity is enforced throughout the experimental pipeline:

1. **Fixed Stratified Split**:
   - Total dataset: 2,010 records across 10 waterfall destinations.
   - 80% Training set: 1,600 records (160 per site).
   - 20% Held-Out Testing set: 410 records (41 per site).
   - `random_state = 42` is strictly preserved across all scripts.
2. **Preprocessing Isolation**:
   - `StandardScaler`, `KMeans`, and `OneHotEncoder` are fitted **strictly on the 1,600 training records**.
   - Held-out test data is transformed using pre-fitted parameters without allowing test distributions to influence any model parameter.
3. **Training-Only Cross-Validation**:
   - All hyperparameter grid searches (RF, Extra Trees, Gradient Boosting), feature engineering ablations, and K-Means selection decisions were performed using 5-fold cross-validation **strictly within the 1,600-record training set**.
4. **Single-Pass Test Set Evaluation**:
   - The 410-record held-out test set remained completely untouched during model development and was evaluated **exactly once** for final comparative benchmarking across all 8 models.

---

## 4. Machine Learning Methodologies & Model Development

### A. Baseline Federated Learning: FedAvg
- **Learning Paradigm**: Decentralized Federated Learning (McMahan et al., 2017).
- **Topology**: 4 regional client corridors (Ranchi East, Ranchi West, Khunti South, Latehar West) performing 25 communication rounds with 5 local SGD epochs ($\eta = 0.01$, $\lambda = 0.001$).
- **Privacy Guarantee**: Clients compute localized gradients without transmitting raw destination records to a central coordinator.

### B. Unsupervised Latent Grouping: K-Means Clustering
- **Rationale**: Destinations span starkly distinct geographic circuits (highland Latehar ridges vs. urban-adjacent Ranchi plateau). K-Means groups observations by environmental/physical conditions prior to regression.
- **K Selection (Silhouette Separation vs. 5-Fold CV Quality)**:
  
  | Clusters ($K$) | Silhouette Score (Train) | CV $R^2$ (5-Fold Train) | CV MAE (Train) | CV RMSE (Train) | Selection Decision |
  |:---:|:---:|:---:|:---:|:---|
  | **$K=2$** | **0.2071** | **0.5141** | 7,864.73 | **9,843.74** | **OPTIMAL (Selected)** |
  | $K=3$ | 0.1266 | 0.5140 | 7,861.16 | 9,843.54 | Sub-optimal separation |
  | $K=4$ | 0.1070 | 0.5150 | 7,845.85 | 9,832.93 | Fragmented clusters |
  | $K=5$ | 0.0942 | 0.5142 | 7,854.96 | 9,840.93 | Redundant sub-grouping |

  *Insight*: While $K=4$ yields a marginal +0.0009 gain in CV $R^2$, $K=2$ achieves the highest global silhouette coefficient (0.2071) with clean separation into **Western Highland/Remote Nature** (Cluster 0, 36.0%) and **Ranchi Plateau Escarpment Corridor** (Cluster 1, 64.0%). $K=2$ was selected for standard cluster augmentation.

### C. Domain Feature Engineering & Ablation Study
Five mathematically meaningful interaction terms were derived from raw physical indicators:
1. `Thermal_Humidity_Index` ($\text{Temperature} \times \text{Humidity}$): Atmospheric visitor comfort index.
2. `Escarpment_Ruggedness` ($\text{Elevation} \times \text{Slope}$): Physical difficulty and scenic waterfall drop intensity.
3. `Tourist_Pull_Capacity` ($\text{Attraction\_Score} \times \text{Infrastructure\_Score}$): Infrastructure-weighted destination draw.
4. `Isolation_Remoteness` ($\text{Dist\_Nearest\_Attraction} \times \text{Road\_Proximity}$): Compounded spatial isolation.
5. `Social_Sentiment_Reach` ($\text{Social\_Media\_Activity} \times [\text{Sentiment\_Score} + 1.0]$): Sentiment-adjusted public engagement.

**5-Fold CV Comparison on Training Data**:
- *Baseline Features (12 vars + $K=2$ clusters)*: CV $R^2 = 0.5141$ | CV MAE = 7,864.73 | CV RMSE = 9,843.74
- *Augmented Features (12 vars + 5 interactions + $K=2$)*: CV $R^2 = 0.5139$ | CV MAE = 7,855.80 | CV RMSE = 9,842.59
- *Decision*: Decision tree ensembles already capture multiplicative non-linearities via orthogonal feature splits. Adding explicit product terms yielded negligible incremental signal (+8.9 MAE diff, -0.0002 $R^2$). The baseline 12-feature set was retained for parsimony.

### D. Random Forest Hyperparameter Optimization (Phase 3)
Evaluated across candidate grids using 5-fold CV on training data:
- Tested configurations: `n_estimators` $\in [300, 500, 800]$, `max_depth` $\in [12, 16, \text{None}]$, `min_samples_split` $\in [2, 5]$, `min_samples_leaf` $\in [1, 2]$, `max_features` $\in [0.7, 1.0]$.
- **Best RF Configuration**: `{'n_estimators': 500, 'max_depth': None, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 0.7}`.
- Training CV: RMSE = 9,759.48 | MAE = 7,860.61 | $R^2 = 0.5218$.

### E. Extra Trees Regressor (Phase 4)
- Algorithm: `sklearn.ensemble.ExtraTreesRegressor` (Extremely Randomized Trees).
- By selecting split thresholds completely at random, Extra Trees achieves stronger variance reduction than standard bagging.
- **Best ET Configuration**: `{'n_estimators': 500, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 1.0}`.
- Training CV: RMSE = 9,771.72 | MAE = 7,972.40 | $R^2 = 0.5200$.

### F. Gradient Boosting Regressor (Phase 5)
- Algorithm: `sklearn.ensemble.GradientBoostingRegressor`.
- Sequential boosting targeting pseudo-residuals.
- **Best GB Configuration**: `{'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 4, 'subsample': 0.8}`.
- Training CV: RMSE = 9,966.71 | MAE = 8,018.37 | $R^2 = 0.5022$.

---

## 5. Comprehensive 8-Model Test Set Benchmark (Held-Out Test Set, $N=410$)

All 8 models were evaluated dynamically on the identical held-out test set ($N=410$ observations, 41 per site, `random_state=42`):

| Model Architecture | Learning Paradigm | Features Used | Held-Out MAE | Held-Out RMSE | Held-Out R² | Held-Out MAPE (%) | Derived Score (100 - MAPE) | Selection Status |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **FedAvg (Federated Baseline)** | Federated Learning (4 Clients) | Raw 12 Vars | 9,184.57 | 12,416.13 | 0.2017 | 17.01% | 82.99% | Baseline Federated Standard |
| **Linear Regression (No Clusters)** | Centralized Linear | Raw 12 Vars | 9,072.72 | 11,108.62 | 0.3610 | 17.91% | 82.09% | Centralized Ablation Benchmark |
| **K-Means + Linear Regression** | Centralized Hybrid | 12 Vars + $K=2$ | 9,017.31 | 11,004.74 | 0.3729 | 17.79% | 82.21% | Hybrid Linear (+0.0119 $\Delta R^2$) |
| **K-Means + Random Forest** | Centralized Hybrid | 12 Vars + $K=2$ | 7,457.17 | 9,601.18 | 0.5226 | **14.92%** | **85.08%** | **Lowest MAPE & Highest Derived Score** |
| **Optimized K-Means + Random Forest** | Centralized Hybrid | 12 Vars + $K=2$ | 7,464.09 | 9,521.03 | 0.5306 | 15.00% | 85.00% | Tuned Subspace RF ($n=500, mf=0.7$) |
| **K-Means + Extra Trees** | Centralized Hybrid | 12 Vars + $K=2$ | **7,431.88** | **9,322.33** | **0.5500** | 14.94% | 85.06% | **WINNER: Lowest MAE & RMSE, Highest R²** |
| **K-Means + Gradient Boosting** | Centralized Hybrid | 12 Vars + $K=2$ | 7,515.41 | 9,662.41 | 0.5165 | 15.08% | 84.92% | Sequential Gradient Boosting |
| **K-Means + Ensemble** | Centralized Hybrid | 12 Vars + $K=2$ | 7,500.67 | 9,509.60 | 0.5317 | 15.11% | 84.89% | Multi-Paradigm Voting Regressor |

*Note*: "Derived Score (100 − MAPE)" reflects relative percentage accuracy. It is strictly a derived regression score, not classification accuracy.

### Metric Leadership Breakdown:
- **Best MAE (Lowest Absolute Error)**: **K-Means + Extra Trees (7,431.88)** — Error reduced by -19.08% relative to baseline FedAvg.
- **Best RMSE (Lowest Extreme Error Variance)**: **K-Means + Extra Trees (9,322.33)** — Error reduced by -24.92% relative to baseline FedAvg.
- **Best R² (Highest Explained Variance)**: **K-Means + Extra Trees (0.5500)** — +0.3483 higher explanatory power than FedAvg.
- **Best MAPE (Lowest Relative Percentage Error)**: **K-Means + Random Forest (14.92%)** — Closely followed by Extra Trees (14.94%).
- **Best Derived Score (100 − MAPE)**: **K-Means + Random Forest (85.08%)**.
- **Best Overall Practical Model**: **K-Means + Extra Trees**, which simultaneously achieves the lowest MAE, lowest RMSE, and highest $R^2$.

---

## 6. Unseen-Site Generalization Experiment (Phase 10)

To evaluate spatial transferability, a **5-fold Leave-2-Sites-Out grouped cross-validation** was executed across all 10 waterfall destinations:
- In each fold, 2 complete destination sites were held out as the test set (402 records), and models were trained on the remaining 8 sites (1,608 records).
- No observations from the test sites were present in the training set during that fold.

| Model Architecture | Unseen MAE | Unseen RMSE | Unseen R² | Unseen MAPE (%) | Unseen Derived Score |
|:---|:---:|:---:|:---:|:---:|:---:|
| **FedAvg (Ridge Surrogate)** | **11,530.72** | **14,158.01** | **-0.6678** | **21.89%** | **78.11%** |
| **K-Means + Random Forest** | 11,704.04 | 14,284.91 | -0.7815 | 22.47% | 77.53% |
| **K-Means + Gradient Boosting** | 11,821.72 | 14,405.17 | -0.8034 | 22.67% | 77.33% |
| **K-Means + Linear Regression** | 11,989.64 | 14,793.13 | -0.9186 | 22.88% | 77.12% |
| **Optimized K-Means + Random Forest** | 12,225.47 | 14,717.10 | -0.9581 | 23.68% | 76.32% |
| **K-Means + Extra Trees** | 12,486.05 | 15,138.32 | -1.1596 | 24.20% | 75.80% |

### Methodological Insights on Generalization:
1. **Random Stratified vs. Spatial Generalization**:
   - The random 80/20 held-out test benchmark ($R^2 \approx 0.55$, $\text{MAPE} \approx 14.9\%$) measures model ability to generalize across seasonal and weather variations for destinations that exist in the training set.
   - The Leave-2-Sites-Out benchmark ($\text{MAPE} \approx 21.9\%\text{--}24.2\%$) evaluates zero-shot transferability to entirely unvisited destination corridors with distinct baseline visitor popularity.
2. **Negative Out-of-Sample $R^2$**:
   - When evaluating completely unseen destinations, baseline popularity shifts (e.g., Lodh Falls averaging ~84,500 vs. Dassam Falls averaging ~46,300) mean that predicting a distant unseen site without local calibration incurs higher variance than the overall training mean.
3. **Linear vs. Tree Model Trade-Off under Spatial Shift**:
   - Regularized linear models (Ridge / FedAvg surrogate) exhibit slightly narrower error under zero-shot transfer (MAE 11,530 vs 12,486), whereas tree ensembles (Extra Trees, Random Forest) deliver far superior accuracy when site topographic signatures are represented in the training pool.

---

## 7. Downstream Supply Chain Integration (Phase 12)

The baseline SmartTour supply-chain model remains **100% untouched** and is driven by the validated FedAvg demand signal. The improved hybrid model is integrated side-by-side as an **optional downstream experiment**:

| Supply Chain Metric | Baseline SmartTour (FedAvg Signal) | Optional Improved Experiment (K-Means + Ensemble Signal) | Absolute Difference ($\Delta$) |
|:---|:---:|:---:|:---:|
| **Demand Model Input** | FedAvg (Federated Global Model) | K-Means + Ensemble (Hybrid ML) | — |
| **Forecast Error CV (MAPE)** | 17.01% ($CV = 0.1701$) | **15.11% ($CV = 0.1511$)** | -1.90 percentage points |
| **Allocated Annual Arrivals** | 500,000 visitor-days | 500,000 visitor-days | 0 (Identical Baseline) |
| **Depots Opened** | 1 (Ranchi City) | 1 (Ranchi City) | Same Optimal Topology |
| **Total SC Cost (Rs M)** | 4.597 | **4.580** | **-Rs 0.017M (-Rs 17,000/yr)** |
| **Controllable Emissions (t CO2e)** | 113.7 | 117.0 | +3.3 t CO2e |
| **Service Fill Rate (%)** | 99.51% | **99.56%** | **+0.05 percentage points** |
| **Deteriorating Spoilage (%)** | 5.46% | **5.11%** | **-0.35 percentage points** |
| **Net System Profit (Rs M)** | 74.451 | **76.970** | **+Rs 2.519M (+3.38%)** |

*Preservation Notice*: All baseline B1–B5 policy costs, investment sweeps ($z^* = 0.75$), and carbon switching thresholds (Rs 7,500/t) remain identical in `models/pipeline_results.pkl`.

---

## 8. Complete 25-Sheet Excel Workbook Architecture

The generated decision workbook `SmartTour_Jharkhand_Final_Results.xlsx` contains 25 formatted sheets:

- **Original Baseline Sheets (Sheets 1–19 Preserved Intact)**:
  1. *Executive Summary*
  2. *Dataset Summary*
  3. *Data Provenance*
  4. *Original 5-Site Validation*
  5. *10-Site Expanded Instance*
  6. *Feature Analysis*
  7. *ML Training Configuration*
  8. *Local Model Results*
  9. *Centralized Model Results*
  10. *Federated Model Results*
  11. *Model Comparison*
  12. *Federated Training History*
  13. *10-Site Demand Predictions*
  14. *SmartTour Results*
  15. *Investment Analysis*
  16. *Carbon Sensitivity*
  17. *Resilience Analysis*
  18. *Parameters & Provenance*
  19. *Methodology & Limitations*
- **Hybrid & Advanced Machine Learning Sheets (Sheets 20–25)**:
  20. *Hybrid Model Comparison*: Global 8-model benchmark, deltas relative to FedAvg, regional corridor metrics, and embedded MAE/RMSE chart.
  21. *KMeans Cluster Analysis*: Silhouette analysis across $K=2..6$, feature centroids, and waterfall cross-tabulation.
  22. *Model Predictions*: Granular observation-level test log ($N=410$) recording predictions and absolute errors across all 8 models.
  23. *Per-Site Model Comparison*: Destination-by-destination observed footfall vs. model forecasts and downstream supply chain comparison.
  24. *Hyperparameter Optimization*: 5-fold CV grid searches for RF, Extra Trees, and Gradient Boosting, plus domain feature engineering ablation.
  25. *Unseen-Site Generalization*: 5-fold Leave-2-Sites-Out spatial transferability benchmark and geographic generalization analysis.

---

## 9. Important Scientific Disclosures & Limitations

1. **Proxy Target Nature**: `Crowd_Density(yearly)` is an empirical regression proxy for annual tourism footfall intensity. It does not represent audited turnstile ticket revenue or GPS tracking.
2. **Paper STP Comparison**: The original Bhattacharjee et al. (2026) paper reports an $R^2 = 0.9448$ for a **Standard Tourism Potential (STP)** index prediction task. That is a completely different target and must **not** be conflated with the `Crowd_Density(yearly)` visitor regression benchmark.
3. **Centralized vs. Federated Learning Distinction**:
   - `FedAvg` is a privacy-preserving federated architecture that trains without aggregating client data.
   - All tree and hybrid models (Random Forest, Extra Trees, Gradient Boosting, Ensemble) require pooled centralized data. They provide a performance benchmark for centralized analytics but do not offer federated data isolation.
4. **Augmented Dataset**: The 10-site dataset includes bootstrap model-augmented records for 5 extension sites. These serve to stress-test multi-node supply-chain routing and network scalability.
5. **Spatial Transferability**: Random train/test splits evaluate interpolation within known destinations ($R^2 \approx 0.55$), whereas zero-shot destination transferability requires site-specific baseline calibration.
