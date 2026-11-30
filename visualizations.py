"""
================================================================================
SmartTour: Publication-Quality Visualizations Engine (Phase 18)
================================================================================
Author: Antigravity Agent
Project: SmartTour
Generates 10 high-resolution plots under results/plots/:
  1. 01_model_r2_comparison.png
  2. 02_model_rmse_comparison.png
  3. 03_model_mae_comparison.png
  4. 04_model_mape_comparison.png
  5. 05_dataset_wise_performance.png
  6. 06_nn_architecture_comparison.png
  7. 07_kmeans_silhouette_k_selection.png
  8. 08_cross_site_spatial_transfer_performance.png
  9. 09_actual_vs_predicted_best_model.png
 10. 10_residual_distribution_best_model.png
================================================================================
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PLOTS_DIR = os.path.join("results", "plots")
MODELS_DIR = "models"

def set_plot_style():
    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans',
        'font.family': 'sans-serif',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 13,
        'figure.dpi': 300
    })

def generate_all_plots(print_diagnostics=True):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    set_plot_style()
    
    comp_file = os.path.join(MODELS_DIR, "multidataset_model_comparison.csv")
    df_comp = pd.read_csv(comp_file)
    
    # --------------------------------------------------------------------------
    # 1. Model R² Comparison (01_model_r2_comparison.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    df_sorted = df_comp.sort_values(by="R2", ascending=True)
    colors = ['#1f77b4' if 'Neural' in m else ('#2ca02c' if 'Extra' in m or 'Forest' in m or 'Ensemble' in m or 'Gradient' in m else '#7f7f7f') for m in df_sorted['Model']]
    bars = ax.barh(df_sorted['Model'], df_sorted['R2'], color=colors, edgecolor='black', alpha=0.85)
    ax.set_xlabel("Coefficient of Determination ($R^2$) on Held-Out Test Set (N=410)")
    ax.set_title("Tourism Demand Model Comparison: Coefficient of Determination ($R^2$)")
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va='center', fontsize=9, fontweight='bold')
    ax.set_xlim(0, 0.65)
    plt.tight_layout()
    p1 = os.path.join(PLOTS_DIR, "01_model_r2_comparison.png")
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 1] Saved: {p1}")

    # --------------------------------------------------------------------------
    # 2. Model RMSE Comparison (02_model_rmse_comparison.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    df_sorted = df_comp.sort_values(by="RMSE", ascending=False)
    colors = ['#d62728' if 'FedAvg' in m else ('#1f77b4' if 'Neural' in m else '#2ca02c') for m in df_sorted['Model']]
    bars = ax.barh(df_sorted['Model'], df_sorted['RMSE'], color=colors, edgecolor='black', alpha=0.85)
    ax.set_xlabel("Root Mean Squared Error (RMSE) on Held-Out Test Set (N=410)")
    ax.set_title("Tourism Demand Model Comparison: Prediction Error (RMSE)")
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 150, bar.get_y() + bar.get_height()/2, f"{w:,.0f}", va='center', fontsize=9, fontweight='bold')
    ax.set_xlim(0, 14000)
    plt.tight_layout()
    p2 = os.path.join(PLOTS_DIR, "02_model_rmse_comparison.png")
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 2] Saved: {p2}")

    # --------------------------------------------------------------------------
    # 3. Model MAE Comparison (03_model_mae_comparison.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    df_sorted = df_comp.sort_values(by="MAE", ascending=False)
    colors = ['#d62728' if 'FedAvg' in m else ('#1f77b4' if 'Neural' in m else '#2ca02c') for m in df_sorted['Model']]
    bars = ax.barh(df_sorted['Model'], df_sorted['MAE'], color=colors, edgecolor='black', alpha=0.85)
    ax.set_xlabel("Mean Absolute Error (MAE) on Held-Out Test Set (N=410)")
    ax.set_title("Tourism Demand Model Comparison: Mean Absolute Error (MAE)")
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 120, bar.get_y() + bar.get_height()/2, f"{w:,.1f}", va='center', fontsize=9, fontweight='bold')
    ax.set_xlim(0, 11000)
    plt.tight_layout()
    p3 = os.path.join(PLOTS_DIR, "03_model_mae_comparison.png")
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 3] Saved: {p3}")

    # --------------------------------------------------------------------------
    # 4. Model MAPE Comparison (04_model_mape_comparison.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    df_sorted = df_comp.sort_values(by="MAPE", ascending=False)
    colors = ['#ff7f0e' if 'Linear' in m else ('#1f77b4' if 'Neural' in m else '#2ca02c') for m in df_sorted['Model']]
    bars = ax.barh(df_sorted['Model'], df_sorted['MAPE'], color=colors, edgecolor='black', alpha=0.85)
    ax.set_xlabel("Mean Absolute Percentage Error (MAPE %)")
    ax.set_title("Tourism Demand Model Comparison: Percentage Error (MAPE %)")
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.2, bar.get_y() + bar.get_height()/2, f"{w:.2f}%", va='center', fontsize=9, fontweight='bold')
    ax.set_xlim(0, 21)
    plt.tight_layout()
    p4 = os.path.join(PLOTS_DIR, "04_model_mape_comparison.png")
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 4] Saved: {p4}")

    # --------------------------------------------------------------------------
    # 5. Dataset-Wise / Multi-Paradigm Overview (05_dataset_wise_performance.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(df_comp))
    width = 0.35
    ax.bar(x - width/2, df_comp['R2'] * 100, width, label='R² (%)', color='#2ca02c', alpha=0.85)
    ax.bar(x + width/2, df_comp['Derived Score (100 − MAPE)'], width, label='Derived Score (100 - MAPE %)', color='#1f77b4', alpha=0.85)
    ax.set_ylabel("Score / Performance Percentage (%)")
    ax.set_title("Multi-Paradigm Performance Synthesis: R² vs Derived Score (100 - MAPE)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" + ", "\n+ ").replace(" (Tuned)", "\nTuned") for m in df_comp['Model']], rotation=45, ha='right', fontsize=8)
    ax.legend(loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    p5 = os.path.join(PLOTS_DIR, "05_dataset_wise_performance.png")
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 5] Saved: {p5}")

    # --------------------------------------------------------------------------
    # 6. NN Architecture Comparison (06_nn_architecture_comparison.png)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    arch_file = os.path.join(MODELS_DIR, "pipeline_nn_architecture_comparison.csv")
    df_arch = pd.read_csv(arch_file)
    
    bars1 = ax1.bar(df_arch['Architecture'], df_arch['Val_RMSE'], color=['#2ca02c', '#1f77b4', '#ff7f0e'], edgecolor='black')
    ax1.set_title("Validation RMSE by Architecture (Lower is Better)")
    ax1.set_ylabel("Validation RMSE")
    ax1.grid(axis='y', linestyle='--', alpha=0.6)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 30, f"{b.get_height():.1f}", ha='center', fontsize=9, fontweight='bold')
        
    bars2 = ax2.bar(df_arch['Architecture'], df_arch['Val_R2'], color=['#2ca02c', '#1f77b4', '#ff7f0e'], edgecolor='black')
    ax2.set_title("Validation $R^2$ by Architecture (Higher is Better)")
    ax2.set_ylabel("Validation $R^2$")
    ax2.grid(axis='y', linestyle='--', alpha=0.6)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005, f"{b.get_height():.4f}", ha='center', fontsize=9, fontweight='bold')
    ax2.set_ylim(0.40, 0.50)
    
    plt.suptitle("Pipeline Neural Network: Architecture Search Results", fontsize=13)
    plt.tight_layout()
    p6 = os.path.join(PLOTS_DIR, "06_nn_architecture_comparison.png")
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 6] Saved: {p6}")

    # --------------------------------------------------------------------------
    # 7. K-Means Silhouette & Selection (07_kmeans_silhouette_k_selection.png)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    k_file = os.path.join(MODELS_DIR, "waterfall_k_selection.csv")
    df_k = pd.read_csv(k_file)
    
    ax1.plot(df_k['K'], df_k['Silhouette_Score'], marker='o', color='#1f77b4', linewidth=2, markersize=8)
    ax1.plot(2, df_k.loc[df_k['K'] == 2, 'Silhouette_Score'].values[0], marker='*', color='#d62728', markersize=16, label='Optimal (K=2)')
    ax1.set_title("Silhouette Coefficient vs Cluster Count K")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Silhouette Score")
    ax1.set_xticks(df_k['K'])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    ax2.plot(df_k['K'], df_k['Inertia'], marker='s', color='#ff7f0e', linewidth=2, markersize=8)
    ax2.set_title("K-Means Inertia (Elbow Curve)")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Sum of Squared Distances (Inertia)")
    ax2.set_xticks(df_k['K'])
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle("Unsupervised Clustering Diagnostics: K-Selection Analysis ($K \\in [2, 6]$)", fontsize=13)
    plt.tight_layout()
    p7 = os.path.join(PLOTS_DIR, "07_kmeans_silhouette_k_selection.png")
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 7] Saved: {p7}")

    # --------------------------------------------------------------------------
    # 8. Cross-Site Spatial Transfer Performance (08_cross_site_spatial_transfer_performance.png)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    gen_file = os.path.join(MODELS_DIR, "cross_dataset_generalization.csv")
    df_gen = pd.read_csv(gen_file)
    gen_summary = df_gen.groupby("Model")[["MAE", "RMSE", "MAPE"]].mean().reset_index()
    gen_summary = gen_summary.sort_values(by="MAE", ascending=True)
    
    colors = ['#1f77b4' if 'Neural' in m else ('#2ca02c' if 'Extra' in m or 'Random' in m else '#7f7f7f') for m in gen_summary['Model']]
    bars = ax.bar(gen_summary['Model'], gen_summary['MAE'], color=colors, edgecolor='black', alpha=0.85)
    ax.set_ylabel("Mean Spatial Transfer MAE (Unseen Destinations)")
    ax.set_title("Spatial Transferability: 5-Fold Leave-2-Sites-Out Generalization Error")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.set_xticks(range(len(gen_summary)))
    ax.set_xticklabels([m.replace(" + ", "\n+ ") for m in gen_summary['Model']], rotation=0, fontsize=9)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 200, f"{b.get_height():,.0f}", ha='center', fontsize=9, fontweight='bold')
    ax.set_ylim(0, 14500)
    plt.tight_layout()
    p8 = os.path.join(PLOTS_DIR, "08_cross_site_spatial_transfer_performance.png")
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 8] Saved: {p8}")

    # --------------------------------------------------------------------------
    # 9. Actual vs Predicted for Best Model (09_actual_vs_predicted_best_model.png)
    # --------------------------------------------------------------------------
    # Best model is K-Means + Extra Trees
    with open(os.path.join(MODELS_DIR, "kmeans_extra_trees.pkl"), "rb") as f:
        et_pkg = pickle.load(f)
    
    import train_federated_model
    data = train_federated_model.load_and_preprocess_data()
    X_test_s = data['X_test_s']
    y_test = data['y_test']
    
    km = et_pkg['kmeans']
    ohe = et_pkg['encoder']
    model = et_pkg['model']
    
    clusters = km.predict(X_test_s)
    clusters_ohe = ohe.transform(clusters.reshape(-1, 1))
    X_test_hybrid = np.hstack([X_test_s, clusters_ohe])
    y_pred = model.predict(X_test_hybrid)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.45, color='#2ca02c', edgecolors='none', s=25, label='Test Observations (N=410)')
    min_val = min(y_test.min(), y_pred.min()) - 2000
    max_val = max(y_test.max(), y_pred.max()) + 2000
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction (1:1)')
    ax.set_xlabel("Actual Annual Crowd Density (Visitors/Year)")
    ax.set_ylabel("Predicted Annual Crowd Density (Visitors/Year)")
    ax.set_title("Best Model: Actual vs Predicted Demand (K-Means + Extra Trees)")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper left')
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    plt.tight_layout()
    p9 = os.path.join(PLOTS_DIR, "09_actual_vs_predicted_best_model.png")
    fig.savefig(p9, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 9] Saved: {p9}")

    # --------------------------------------------------------------------------
    # 10. Residual Distribution for Best Model (10_residual_distribution_best_model.png)
    # --------------------------------------------------------------------------
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=30, density=True, alpha=0.65, color='#2ca02c', edgecolor='black', label='Empirical Residuals')
    
    # Kernel / normal overlay
    from scipy.stats import norm
    mu_r, std_r = np.mean(residuals), np.std(residuals)
    x_lin = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x_lin, norm.pdf(x_lin, mu_r, std_r), 'r-', linewidth=2, label=f"Normal Fit ($\\mu$={mu_r:.1f}, $\\sigma$={std_r:.1f})")
    ax.axvline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.set_xlabel("Residual Error (Actual - Predicted)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Residual Distribution: Best Model (K-Means + Extra Trees)")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    plt.tight_layout()
    p10 = os.path.join(PLOTS_DIR, "10_residual_distribution_best_model.png")
    fig.savefig(p10, dpi=300)
    plt.close(fig)
    if print_diagnostics: print(f"  [PLOT 10] Saved: {p10}")

    if print_diagnostics:
        print("\nAll 10 publication-quality plots successfully generated in results/plots/!")

if __name__ == "__main__":
    generate_all_plots(print_diagnostics=True)
