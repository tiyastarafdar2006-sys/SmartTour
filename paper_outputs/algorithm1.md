# Algorithm 1: Hybrid K-Means + Machine Learning STP Prediction Framework

```latex
\begin{algorithm}[H]
\caption{Hybrid K-Means ML/DL Sustainable Tourism Potential (STP) Modeling}
\label{alg:hybrid_stp}
\begin{algorithmic}[1]
\REQUIRE Dataset $\mathcal{D} = \{(\mathbf{x}_i, y_i, \text{site}_i, \text{origin}_i)\}_{i=1}^N$ with 13 environmental, infrastructure, and crowd indicators.
\REQUIRE Reference STP weight vector $\mathbf{w} = (w_T, w_C, w_I, w_R, w_M, w_W) = (0.25, 0.15, 0.20, 0.20, 0.10, 0.10)$.
\REQUIRE Classification cutoffs $\theta_{\text{low}} = 0.33, \theta_{\text{high}} = 0.66$.
\ENSURE Trained predictors $f_{\text{hybrid}}$, predicted destination potential $\widehat{\text{STP}}$, and category assignments.

\STATE \textbf{Step 1: Stratified Partitioning}
\STATE Partition $\mathcal{D}$ into stratified training subset $\mathcal{D}_{\text{train}}$ (1,600 rows, 160/site) and held-out test subset $\mathcal{D}_{\text{test}}$ (410 rows, 41/site) using seed $s$.

\STATE \textbf{Step 2: Training Min-Max Ground Truth Derivation}
\STATE Compute feature extrema $\mathbf{x}^{\min}, \mathbf{x}^{\max}$ exclusively on $\mathcal{D}_{\text{train}}$.
\STATE For each sample in $\mathcal{D}_{\text{train}}$ and $\mathcal{D}_{\text{test}}$, evaluate components $T, C, I, R, M, W$ and derive ground-truth index:
$$\text{STP} = w_T T + w_C C + w_I I + w_R R + w_M M + w_W W, \quad \text{clipped to } [0, 1].$$

\STATE \textbf{Step 3: Feature Standardization}
\STATE Fit $\mu_{\text{train}}, \sigma_{\text{train}}$ on raw features $\mathbf{X}_{\text{train}}$, standardizing:
$$\mathbf{Z}_{\text{train}} = (\mathbf{X}_{\text{train}} - \mu_{\text{train}}) / \sigma_{\text{train}}, \quad \mathbf{Z}_{\text{test}} = (\mathbf{X}_{\text{test}} - \mu_{\text{train}}) / \sigma_{\text{train}}.$$

\STATE \textbf{Step 4: Unsupervised Cluster Selection & Augmentation}
\STATE For $K \in \{2, 3, 4, 5, 6\}$, fit $K$-Means on $\mathbf{Z}_{\text{train}}$ and compute Silhouette score $S(K)$.
\STATE Select $K^* = \arg\max_K S(K)$. Fit $K^*$-Means on $\mathbf{Z}_{\text{train}}$ and obtain one-hot cluster encodings:
$$\mathbf{Z}_{\text{train}}^{\text{hyb}} = [\mathbf{Z}_{\text{train}} \;\Vert\; \text{OHE}(\text{cluster}_{\text{train}})], \quad \mathbf{Z}_{\text{test}}^{\text{hyb}} = [\mathbf{Z}_{\text{test}} \;\Vert\; \text{OHE}(\text{cluster}_{\text{test}})].$$

\STATE \textbf{Step 5: Regressor Benchmark Fitting}
\STATE Train Plain ($f(\mathbf{Z})$) and Hybrid ($f(\mathbf{Z}^{\text{hyb}})$) variants for:
\STATE \quad \textbullet\ Linear Regression, Ridge Regression, Random Forest, Extra Trees, Gradient Boosting
\STATE \quad \textbullet\ PyTorch Dense ANN ($64\to 32\to 1$ and $128\to 64\to 32\to 1$) with validation early stopping
\STATE \quad \textbullet\ Feature-Sequence LSTM (non-temporal grouped progression $T\to C\to I\to R\to M\to W$)

\STATE \textbf{Step 6: Discrete STP Classification}
\STATE Assign classes $c_i \in \{\text{Low}, \text{Moderate}, \text{High}\}$ based on $\theta_{\text{low}}, \theta_{\text{high}}$.
\STATE Train Random Forest and MLP classifiers to evaluate discrete category discriminability.

\STATE \textbf{Step 7: Non-Circular and Spatial Generalization Validation}
\STATE Perform Forecast-then-Score evaluation (predict crowd $\widehat{y}_{\text{crowd}}$ from non-crowd features $\to$ plug into $M \to \widehat{\text{STP}}$).
\STATE Perform Leave-2-Sites-Out spatial CV across 5 fixed regional folds to assess transferability.
\end{algorithmic}
\end{algorithm}
```
