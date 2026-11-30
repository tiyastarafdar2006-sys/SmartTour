# Reproduction Guide: Sustainable Tourism Potential (STP) Paper

This directory contains the complete codebase, artifacts, figures, and tables to reproduce all empirical findings presented in the conference paper:
**"Hybrid K-Means + ML/DL prediction of Sustainable Tourism Potential (STP) for waterfalls in Jharkhand"**.

---

## 1. Environment Setup

Ensure Python 3.10+ is available. Install all required dependencies:

```bash
pip install -r requirements_paper.txt
```

Core libraries utilized:
- `numpy` (>=1.24.0)
- `pandas` (>=2.0.0)
- `scipy` (>=1.10.0)
- `scikit-learn` (>=1.3.0)
- `torch` (>=2.0.0)
- `matplotlib` (>=3.7.0)

---

## 2. Fast Verification (Smoke Test)

To execute a rapid validation run across all experiments (~1-2 minutes):

```bash
python -m paper_stp.run_paper_experiments --quick
```

`--quick` executes 2 random seeds, 25 epochs for neural networks, and 35 trees for tree ensembles.

---

## 3. Full Paper Replication (All 10 Seeds & Full Epochs)

To execute the complete experimental suite:

```bash
python -m paper_stp.run_paper_experiments
```

This generates:
- **E1**: 10-seed stratified split benchmark (1,600 train / 410 test) with 95% Confidence Intervals (Table T3).
- **E2**: 5-fold Leave-2-Sites-Out grouped spatial cross-validation (Table T4).
- **E3**: Non-circular forecast-then-score evaluation with site-level Spearman rho and Kendall tau (Table T5).
- **E3 Extension**: Forecast-error injection (+-10%, +-20%, +-30% bias and noise) (Table T5b).
- **E4**: Paired Wilcoxon signed-rank significance tests and bootstrap 95% CIs (Table T6).
- **E5**: K-Means clustering analysis across K in {2..6} and contingency tables (Tables T5c, T5d).
- **E6**: Weight sensitivity analysis (+-10% and equal weights) (Table T7).
- **E7**: Data-origin robustness assessment (1,005 Kaggle vs 2,010 total records) (Table E7).
- **E8**: Leave-one-component-group-out feature ablation (Table E8).
- **E9**: Permutation and tree MDI feature importance (Table E9).
- **E10**: Destination-level actual vs predicted ranking agreement (Table T9).
- **T10**: Road Proximity direction comparison (As-Is vs Inverted 1-minmax).
- **T11**: Destination component breakdown (T, C, I, R, M, W per site).
- **T12**: Primary ML benchmark: predicting annual visitor footfall (Tables T12a, T12b, T12c).

---

## 4. Deliverables Generated

Outputs are written exclusively to `paper_outputs/`:
- `tables/`: Tables T1 to T12 in both `.csv` and publication-ready LaTeX `.tex` (booktabs format).
- `figures/`: Figures F1 to F11 in 300 DPI `.png` and vector `.pdf`.
- `algorithm1.md`: Algorithmic pseudo-code.
- `RESULTS_FOR_WRITER.md`: Detailed empirical narrative for paper drafting.
- `CHANGELOG.md`: Log of all numerical updates and new additions.
- `verification.txt`: Automated verification log verifying text citations against CSV outputs.
- `run_log.txt`: Timestamped execution log.
