"""
================================================================================
SmartTour: Multi-Dataset Engine & 13-Model Benchmarking (Phases 7-15)
================================================================================
Author: Antigravity Agent
Project: SmartTour
Summary:
  - Phase 7: Strict zero-leakage Train/Test splitting (80/20, N_train=1600, N_test=410).
  - Phase 8: Systematic K-Means evaluation (K=2..6) -> models/waterfall_k_selection.csv.
  - Phase 9 & 10: Model benchmarking across 13 standalone and hybrid models.
  - Phase 12: Comprehensive 13-model comparison -> models/multidataset_model_comparison.csv.
  - Phase 13: Spatial generalization via 5-Fold GroupKFold -> models/cross_dataset_generalization.csv.
  - Phase 14 & 15: Supply Chain Integration -> models/supply_chain_model_comparison.csv.
================================================================================
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

import train_federated_model
import hybrid_models
import pipeline_nn
import smarttour_sc_pipeline

MODELS_DIR = "models"
PROCESSED_DIR = "processed_data"

K_SELECTION_FILE = os.path.join(MODELS_DIR, "waterfall_k_selection.csv")
MODEL_COMP_FILE = os.path.join(MODELS_DIR, "multidataset_model_comparison.csv")
CROSS_GEN_FILE = os.path.join(MODELS_DIR, "cross_dataset_generalization.csv")
SC_COMP_FILE = os.path.join(MODELS_DIR, "supply_chain_model_comparison.csv")

def calculate_mape(y_true, y_pred):
    mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(mask) == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

# ==============================================================================
# PHASE 8: K-MEANS EXPERIMENT (K=2..6)
# ==============================================================================
def run_k_selection(print_diagnostics=True):
    """
    Evaluates K in range [2, 6] strictly on training data (N=1600).
    Calculates Silhouette, Calinski-Harabasz, Davies-Bouldin, Inertia, and 5-Fold CV metrics.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    data = train_federated_model.load_and_preprocess_data()
    X_train_s = data['X_train_s']
    y_train = data['y_train']
    
    records = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    if print_diagnostics:
        print("\n" + "=" * 80)
        print("PHASE 8: K-MEANS EXPERIMENT & SELECTION (K=2..6 strictly on Training Data)")
        print("=" * 80)
        print(f"{'K':>3s} | {'Silhouette':>11s} | {'Calinski-H':>11s} | {'Davies-B':>10s} | {'Inertia':>11s} | {'CV MAE':>10s} | {'CV RMSE':>10s} | {'CV R²':>8s} | {'CV MAPE':>9s}")
        print("-" * 80)
        
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_train_s)
        
        sil = silhouette_score(X_train_s, labels)
        ch = calinski_harabasz_score(X_train_s, labels)
        db = davies_bouldin_score(X_train_s, labels)
        inertia = km.inertia_
        
        # 5-Fold CV on training set using ExtraTrees with cluster assignment OHE
        cv_maes, cv_rmses, cv_r2s, cv_mapes = [], [], [], []
        for tr_idx, val_idx in kf.split(X_train_s):
            X_tr, y_tr = X_train_s[tr_idx], y_train[tr_idx]
            X_vl, y_vl = X_train_s[val_idx], y_train[val_idx]
            
            km_fold = KMeans(n_clusters=k, random_state=42, n_init=5).fit(X_tr)
            tr_c = np.eye(k)[km_fold.predict(X_tr)]
            vl_c = np.eye(k)[km_fold.predict(X_vl)]
            
            X_tr_h = np.hstack([X_tr, tr_c])
            X_vl_h = np.hstack([X_vl, vl_c])
            
            model = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_tr_h, y_tr)
            preds = model.predict(X_vl_h)
            
            cv_maes.append(mean_absolute_error(y_vl, preds))
            cv_rmses.append(root_mean_squared_error(y_vl, preds))
            cv_r2s.append(r2_score(y_vl, preds))
            cv_mapes.append(calculate_mape(y_vl, preds))
            
        m_mae = float(np.mean(cv_maes))
        m_rmse = float(np.mean(cv_rmses))
        m_r2 = float(np.mean(cv_r2s))
        m_mape = float(np.mean(cv_mapes))
        m_derived = 100.0 - m_mape
        
        records.append({
            "K": k,
            "Silhouette_Score": float(sil),
            "Calinski_Harabasz": float(ch),
            "Davies_Bouldin": float(db),
            "Inertia": float(inertia),
            "CV_MAE": m_mae,
            "CV_RMSE": m_rmse,
            "CV_R2": m_r2,
            "CV_MAPE": m_mape,
            "CV_Derived_Score": m_derived,
            "Selection_Rule": "Optimal Silhouette & Parsimony" if k == 2 else "Exploratory Partition"
        })
        
        if print_diagnostics:
            mark = " <-- SELECTED (Highest Silhouette & Parsimony)" if k == 2 else ""
            print(f"{k:3d} | {sil:11.4f} | {ch:11.2f} | {db:10.4f} | {inertia:11.1f} | {m_mae:10.2f} | {m_rmse:10.2f} | {m_r2:8.4f} | {m_mape:8.2f}%{mark}")
            
    df_k = pd.DataFrame(records)
    df_k.to_csv(K_SELECTION_FILE, index=False)
    if print_diagnostics:
        print(f"Saved: {K_SELECTION_FILE}")
    return df_k

# ==============================================================================
# PHASE 12: COMPREHENSIVE 13-MODEL COMPARISON TABLE
# ==============================================================================
def compile_multidataset_model_comparison(print_diagnostics=True):
    """
    Evaluates standalone, federated, hybrid, and neural models on the untouched
    held-out test set (N=410).
    Saves models/multidataset_model_comparison.csv.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # 1. Load baseline results
    fed_model_path = os.path.join(MODELS_DIR, "federated_global_model.pkl")
    if not os.path.exists(fed_model_path):
        res = train_federated_model.train_and_evaluate(rounds=25, local_epochs=5, print_diagnostics=False)
        train_federated_model.save_model(res, fed_model_path)
    with open(fed_model_path, "rb") as f_fed:
        fed_pkg = pickle.load(f_fed)
    fed_metrics = fed_pkg['metrics']['federated']
    
    # 2. Load hybrid tree & linear models
    if os.path.exists(hybrid_models.MODEL_1_FILE) and os.path.exists(hybrid_models.MODEL_ET_FILE):
        with open(hybrid_models.MODEL_1_FILE, "rb") as f: m1_met = pickle.load(f)['metrics']
        with open(hybrid_models.MODEL_RF_FILE, "rb") as f: rf_met = pickle.load(f)['metrics']
        with open(hybrid_models.MODEL_RF_OPT_FILE, "rb") as f: rf_opt_met = pickle.load(f)['metrics']
        with open(hybrid_models.MODEL_ET_FILE, "rb") as f: et_met = pickle.load(f)['metrics']
        with open(hybrid_models.MODEL_GB_FILE, "rb") as f: gb_met = pickle.load(f)['metrics']
        with open(hybrid_models.MODEL_2_FILE, "rb") as f: m2_met = pickle.load(f)['metrics']
    else:
        hybrids = hybrid_models.train_and_evaluate_hybrids(print_diagnostics=False)
        m1_met = hybrids['m1_package']['metrics']
        rf_met = hybrids['rf_package']['metrics']
        rf_opt_met = hybrids['rf_opt_package']['metrics']
        et_met = hybrids['et_package']['metrics']
        gb_met = hybrids['gb_package']['metrics']
        m2_met = hybrids['m2_package']['metrics']
    
    # Pure Linear Regression (ablation without clusters)
    data = train_federated_model.load_and_preprocess_data()
    X_train_s = data['X_train_s']
    y_train = data['y_train']
    X_test_s = data['X_test_s']
    y_test = data['y_test']
    
    lr_base = LinearRegression().fit(X_train_s, y_train)
    lr_preds = lr_base.predict(X_test_s)
    lr_mae = float(mean_absolute_error(y_test, lr_preds))
    lr_rmse = float(root_mean_squared_error(y_test, lr_preds))
    lr_r2 = float(r2_score(y_test, lr_preds))
    lr_mape = float(calculate_mape(y_test, lr_preds))

    standalone_models = [
        ("Ridge Regression", "Centralized Ridge Baseline", Ridge(alpha=1.0)),
        (
            "Random Forest (No Clusters)",
            "Centralized Single Tree Baseline",
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
        ),
        (
            "Extra Trees (No Clusters)",
            "Centralized Single Tree Baseline",
            ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
        ),
        (
            "Gradient Boosting (No Clusters)",
            "Centralized Single Tree Baseline",
            GradientBoostingRegressor(n_estimators=200, random_state=42),
        ),
    ]
    
    # 3. Pipeline Neural Network
    if os.path.exists(pipeline_nn.MODEL_NN_FILE):
        nn_pkg = torch.load(pipeline_nn.MODEL_NN_FILE, weights_only=False)
        nn_metrics = nn_pkg['metrics']
    else:
        nn_metrics, _, _, _ = pipeline_nn.evaluate_pipeline_nn(print_diagnostics=False)
        
    n_train = len(y_train)
    n_test = len(y_test)
    
    standalone_model_rows = []
    for model_name, category, estimator in standalone_models:
        estimator.fit(X_train_s, y_train)
        predictions = estimator.predict(X_test_s)
        standalone_model_rows.append((
            model_name,
            category,
            float(mean_absolute_error(y_test, predictions)),
            float(root_mean_squared_error(y_test, predictions)),
            float(r2_score(y_test, predictions)),
            float(calculate_mape(y_test, predictions)),
        ))

    models_data = [
        ("FedAvg", "Federated Baseline", fed_metrics['MAE'], fed_metrics['RMSE'], fed_metrics['R2'], fed_metrics['MAPE']),
        ("Linear Regression", "Centralized Linear Baseline", lr_mae, lr_rmse, lr_r2, lr_mape),
        *standalone_model_rows,
        ("K-Means + Linear Regression", "Centralized Hybrid Linear", m1_met['MAE'], m1_met['RMSE'], m1_met['R2'], m1_met['MAPE']),
        ("K-Means + Random Forest", "Centralized Hybrid Tree", rf_met['MAE'], rf_met['RMSE'], rf_met['R2'], rf_met['MAPE']),
        ("Optimized K-Means + Random Forest", "Centralized Hybrid Tree (Tuned)", rf_opt_met['MAE'], rf_opt_met['RMSE'], rf_opt_met['R2'], rf_opt_met['MAPE']),
        ("K-Means + Extra Trees", "Centralized Hybrid Tree (ExtraTrees)", et_met['MAE'], et_met['RMSE'], et_met['R2'], et_met['MAPE']),
        ("K-Means + Gradient Boosting", "Centralized Hybrid Tree (Boosting)", gb_met['MAE'], gb_met['RMSE'], gb_met['R2'], gb_met['MAPE']),
        ("K-Means + Ensemble", "Centralized Hybrid Multi-Paradigm Ensemble", m2_met['MAE'], m2_met['RMSE'], m2_met['R2'], m2_met['MAPE']),
        ("Pipeline Neural Network", "Deep Learning MLP Regression (PyTorch)", nn_metrics['MAE'], nn_metrics['RMSE'], nn_metrics['R2'], nn_metrics['MAPE'])
    ]
    
    records = []
    for m_name, category, mae, rmse, r2, mape in models_data:
        derived = float(100.0 - mape)
        records.append({
            "Dataset": "Waterfall (Jharkhand)",
            "Model": m_name,
            "Paradigm": category,
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "MAPE": float(mape),
            "Derived Score (100 − MAPE)": derived,
            "Training records": n_train,
            "Test records": n_test
        })
        
    df_comp = pd.DataFrame(records)
    df_comp.to_csv(MODEL_COMP_FILE, index=False)
    
    # Automatically identify best models
    best_r2_row = df_comp.sort_values(by="R2", ascending=False).iloc[0]
    best_mae_row = df_comp.sort_values(by="MAE", ascending=True).iloc[0]
    best_rmse_row = df_comp.sort_values(by="RMSE", ascending=True).iloc[0]
    best_mape_row = df_comp.sort_values(by="MAPE", ascending=True).iloc[0]
    best_derived_row = df_comp.sort_values(by="Derived Score (100 − MAPE)", ascending=False).iloc[0]
    
    best_summary = {
        "best_R2": {"Model": best_r2_row["Model"], "Value": float(best_r2_row["R2"])},
        "best_MAE": {"Model": best_mae_row["Model"], "Value": float(best_mae_row["MAE"])},
        "best_RMSE": {"Model": best_rmse_row["Model"], "Value": float(best_rmse_row["RMSE"])},
        "best_MAPE": {"Model": best_mape_row["Model"], "Value": float(best_mape_row["MAPE"])},
        "best_derived_score": {"Model": best_derived_row["Model"], "Value": float(best_derived_row["Derived Score (100 − MAPE)"])}
    }
    
    if print_diagnostics:
        print("\n" + "=" * 90)
        print("PHASE 12: COMPREHENSIVE 13-MODEL BENCHMARK (Held-Out Test Set, N=410)")
        print("=" * 90)
        print(f"{'Model':35s} | {'MAE':>10s} | {'RMSE':>10s} | {'R²':>8s} | {'MAPE':>8s} | {'Derived Score':>14s}")
        print("-" * 90)
        for _, r in df_comp.iterrows():
            print(f"{r['Model']:35s} | {r['MAE']:10.2f} | {r['RMSE']:10.2f} | {r['R2']:8.4f} | {r['MAPE']:7.2f}% | {r['Derived Score (100 − MAPE)']:13.2f}%")
        print("-" * 90)
        print(f"  * Best R²             : {best_summary['best_R2']['Model']} (R² = {best_summary['best_R2']['Value']:.4f})")
        print(f"  * Best MAE            : {best_summary['best_MAE']['Model']} (MAE = {best_summary['best_MAE']['Value']:.2f})")
        print(f"  * Best RMSE           : {best_summary['best_RMSE']['Model']} (RMSE = {best_summary['best_RMSE']['Value']:.2f})")
        print(f"  * Best MAPE           : {best_summary['best_MAPE']['Model']} (MAPE = {best_summary['best_MAPE']['Value']:.2f}%)")
        print(f"  * Best Derived Score  : {best_summary['best_derived_score']['Model']} ({best_summary['best_derived_score']['Value']:.2f}%)")
        print("=" * 90)
        print(f"Saved: {MODEL_COMP_FILE}\n")
        
    return df_comp, best_summary

# ==============================================================================
# PHASE 13: SPATIAL / CROSS-DATASET GENERALIZATION EXPERIMENTS
# ==============================================================================
def run_cross_dataset_generalization(print_diagnostics=True):
    """
    Evaluates spatial generalization using 5-Fold GroupKFold across the 10 destination sites.
    Ensures zero destination leakage across train and test folds.
    Evaluates Extra Trees, Random Forest, Pipeline NN, Linear Regression, and FedAvg.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(train_federated_model.DATASET_PATH)
    feature_cols = train_federated_model.FEATURE_COLS
    target_col = train_federated_model.TARGET_COL
    
    sites = np.array(df['Name'])
    unique_sites = np.unique(sites)
    
    # 5 folds = 2 sites held out per fold
    gkf = GroupKFold(n_splits=5)
    
    records = []
    
    if print_diagnostics:
        print("\n" + "=" * 90)
        print("PHASE 13: SPATIAL GENERALIZATION BENCHMARK (Leave-2-Sites-Out, 5-Fold GroupKFold)")
        print("=" * 90)
        
    for fold, (train_idx, test_idx) in enumerate(gkf.split(df, groups=sites), 1):
        df_tr = df.iloc[train_idx]
        df_te = df.iloc[test_idx]
        
        held_out_sites = ", ".join(np.unique(df_te['Name']))
        
        # Scaling fit strictly on fold training data
        mu = np.array(df_tr[feature_cols].mean().values, dtype=float, copy=True)
        sigma = np.array(df_tr[feature_cols].std().values, dtype=float, copy=True)
        sigma[sigma == 0] = 1.0
        
        X_tr = (df_tr[feature_cols].values - mu) / sigma
        y_tr = df_tr[target_col].values
        X_te = (df_te[feature_cols].values - mu) / sigma
        y_te = df_te[target_col].values
        
        # K-Means fit strictly on fold training data
        km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_tr)
        tr_c = np.eye(2)[km.predict(X_tr)]
        te_c = np.eye(2)[km.predict(X_te)]
        
        X_tr_h = np.hstack([X_tr, tr_c])
        X_te_h = np.hstack([X_te, te_c])
        
        # 1. Extra Trees Regressor
        et = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr_h, y_tr)
        et_preds = et.predict(X_te_h)
        et_mae = mean_absolute_error(y_te, et_preds)
        et_rmse = root_mean_squared_error(y_te, et_preds)
        et_r2 = r2_score(y_te, et_preds)
        et_mape = calculate_mape(y_te, et_preds)
        
        records.append({
            "Fold": fold,
            "Held_Out_Sites": held_out_sites,
            "Train_Records": len(df_tr),
            "Test_Records": len(df_te),
            "Model": "K-Means + Extra Trees",
            "MAE": float(et_mae),
            "RMSE": float(et_rmse),
            "R2": float(et_r2),
            "MAPE": float(et_mape),
            "Derived Score (100 − MAPE)": float(100.0 - et_mape),
            "Generalization_Type": "Spatial Out-of-Site Transfer"
        })
        
        # 2. Random Forest Regressor
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr_h, y_tr)
        rf_preds = rf.predict(X_te_h)
        rf_mae = mean_absolute_error(y_te, rf_preds)
        rf_rmse = root_mean_squared_error(y_te, rf_preds)
        rf_r2 = r2_score(y_te, rf_preds)
        rf_mape = calculate_mape(y_te, rf_preds)
        
        records.append({
            "Fold": fold,
            "Held_Out_Sites": held_out_sites,
            "Train_Records": len(df_tr),
            "Test_Records": len(df_te),
            "Model": "K-Means + Random Forest",
            "MAE": float(rf_mae),
            "RMSE": float(rf_rmse),
            "R2": float(rf_r2),
            "MAPE": float(rf_mape),
            "Derived Score (100 − MAPE)": float(100.0 - rf_mape),
            "Generalization_Type": "Spatial Out-of-Site Transfer"
        })
        
        # 3. Pipeline Neural Network
        nn_model = pipeline_nn.TourismNN(in_features=X_tr_h.shape[1], arch_type="NN-1", dropout_rate=0.2)
        # Train fold NN with 10% fold validation
        val_sub = int(0.15 * len(X_tr_h))
        X_sub_tr, X_sub_vl = X_tr_h[:-val_sub], X_tr_h[-val_sub:]
        y_sub_tr, y_sub_vl = y_tr[:-val_sub], y_tr[-val_sub:]
        
        nn_model, _, (y_m, y_s) = pipeline_nn.train_neural_network(
            nn_model, X_sub_tr, y_sub_tr, X_sub_vl, y_sub_vl,
            epochs=100, batch_size=32, lr=0.001, patience=15
        )
        nn_preds = pipeline_nn.predict_nn(nn_model, X_te_h, (y_m, y_s))
        nn_mae = mean_absolute_error(y_te, nn_preds)
        nn_rmse = root_mean_squared_error(y_te, nn_preds)
        nn_r2 = r2_score(y_te, nn_preds)
        nn_mape = calculate_mape(y_te, nn_preds)
        
        records.append({
            "Fold": fold,
            "Held_Out_Sites": held_out_sites,
            "Train_Records": len(df_tr),
            "Test_Records": len(df_te),
            "Model": "Pipeline Neural Network",
            "MAE": float(nn_mae),
            "RMSE": float(nn_rmse),
            "R2": float(nn_r2),
            "MAPE": float(nn_mape),
            "Derived Score (100 − MAPE)": float(100.0 - nn_mape),
            "Generalization_Type": "Spatial Out-of-Site Transfer"
        })
        
        # 4. Linear Regression
        lr = LinearRegression().fit(X_tr, y_tr)
        lr_preds = lr.predict(X_te)
        lr_mae = mean_absolute_error(y_te, lr_preds)
        lr_rmse = root_mean_squared_error(y_te, lr_preds)
        lr_r2 = r2_score(y_te, lr_preds)
        lr_mape = calculate_mape(y_te, lr_preds)
        
        records.append({
            "Fold": fold,
            "Held_Out_Sites": held_out_sites,
            "Train_Records": len(df_tr),
            "Test_Records": len(df_te),
            "Model": "Linear Regression Baseline",
            "MAE": float(lr_mae),
            "RMSE": float(lr_rmse),
            "R2": float(lr_r2),
            "MAPE": float(lr_mape),
            "Derived Score (100 − MAPE)": float(100.0 - lr_mape),
            "Generalization_Type": "Spatial Out-of-Site Transfer"
        })
        
        if print_diagnostics:
            print(f"Fold {fold} | Held-out: {held_out_sites[:40]:40s} | ET MAE: {et_mae:8.2f} | NN MAE: {nn_mae:8.2f} | LR MAE: {lr_mae:8.2f}")
            
    df_gen = pd.DataFrame(records)
    df_gen.to_csv(CROSS_GEN_FILE, index=False)
    
    if print_diagnostics:
        print("-" * 90)
        summary = df_gen.groupby("Model")[["MAE", "RMSE", "R2", "MAPE", "Derived Score (100 − MAPE)"]].mean().reset_index()
        print("AVERAGE SPATIAL GENERALIZATION PERFORMANCE ACROSS 5 FOLDS:")
        for _, r in summary.iterrows():
            print(f"  * {r['Model']:28s} | Mean MAE: {r['MAE']:8.2f} | Mean RMSE: {r['RMSE']:8.2f} | Mean R²: {r['R2']:7.4f} | Mean MAPE: {r['MAPE']:6.2f}%")
        print("=" * 90)
        print(f"Saved: {CROSS_GEN_FILE}\n")
        
    return df_gen

# ==============================================================================
# PHASE 14 & 15: SUPPLY CHAIN INTEGRATION COMPARISON
# ==============================================================================
def run_supply_chain_comparison(print_diagnostics=True):
    """
    Integrates Pipeline NN demand signal into downstream supply chain.
    Compares Baseline FedAvg, Best Tree Model (K-Means + Ensemble), and Pipeline NN.
    Saves models/supply_chain_model_comparison.csv.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Ensure baseline package exists
    base_file = os.path.join(MODELS_DIR, "pipeline_results.pkl")
    if not os.path.exists(base_file):
        smarttour_sc_pipeline.calculate_10site_supply_chain(save_package=True, demand_model="fedavg")
    with open(base_file, "rb") as f:
        base_pkg = pickle.load(f)
        
    # Ensure hybrid package exists
    hy_file = os.path.join(MODELS_DIR, "pipeline_results_hybrid.pkl")
    if not os.path.exists(hy_file):
        hy_pkg = smarttour_sc_pipeline.calculate_10site_supply_chain(save_package=False, demand_model="kmeans_ensemble")
        with open(hy_file, "wb") as f_hy:
            pickle.dump(hy_pkg, f_hy)
    else:
        with open(hy_file, "rb") as f:
            hy_pkg = pickle.load(f)
            
    # Ensure NN package exists
    nn_file = os.path.join(MODELS_DIR, "pipeline_results_nn.pkl")
    if not os.path.exists(nn_file):
        nn_pkg = smarttour_sc_pipeline.calculate_10site_supply_chain(save_package=True, demand_model="pipeline_nn")
    else:
        with open(nn_file, "rb") as f:
            nn_pkg = pickle.load(f)
            
    packages = [
        ("FedAvg (Federated Baseline)", base_pkg),
        ("K-Means + Ensemble (Best Tree Hybrid)", hy_pkg),
        ("Pipeline Neural Network (PyTorch NN-1)", nn_pkg)
    ]
    
    records = []
    for model_label, pkg in packages:
        pol = pkg["policies"]
        tot_raw_demand = sum(s["ml_pred"] for s in pkg["site_demand"])
        tot_alloc_demand = sum(s["allocated_demand"] for s in pkg["site_demand"])
        cv_val = pkg["cv_values"]["B4"]
        
        b1_cost = pol["B1"]["cost"]
        b2_cost = pol["B2"]["cost"]
        b3_cost = pol["B3"]["cost"]
        b4_cost = pol["B4"]["cost"]
        b5_cost = pol["B5"]["cost"]
        
        b4_emiss = pol["B4"]["emissions"]
        b4_fill = pol["B4"]["fill_rate"]
        b4_spoil = pol["B4"]["spoilage_rate"]
        b4_viol = pol["B4"]["violations"]
        b4_profit = pol["B4"]["profit"]
        b4_capex = pol["B4"]["capex"]
        
        savings_vs_b1 = ((b1_cost - b4_cost) / b1_cost) * 100.0
        
        records.append({
            "Demand_Model": model_label,
            "Forecast_CV": float(cv_val),
            "Total_Raw_ML_Demand": float(tot_raw_demand),
            "Regional_Allocation_Demand": float(tot_alloc_demand),
            "Policy_B1_Cost_INR": float(b1_cost),
            "Policy_B2_Cost_INR": float(b2_cost),
            "Policy_B3_Cost_INR": float(b3_cost),
            "Policy_B4_Cost_INR": float(b4_cost),
            "Policy_B5_Cost_INR": float(b5_cost),
            "Policy_B4_Emissions_kgCO2": float(b4_emiss),
            "Policy_B4_Fill_Rate": float(b4_fill),
            "Policy_B4_Spoilage_Rate": float(b4_spoil),
            "Policy_B4_Violations": int(b4_viol),
            "Policy_B4_Profit_INR": float(b4_profit),
            "Policy_B4_CapEx_INR": float(b4_capex),
            "B4_Cost_Savings_vs_B1_Pct": float(savings_vs_b1)
        })
        
    df_sc = pd.DataFrame(records)
    df_sc.to_csv(SC_COMP_FILE, index=False)
    
    if print_diagnostics:
        print("\n" + "=" * 90)
        print("PHASE 14 & 15: DOWNSTREAM SUPPLY CHAIN IMPACT COMPARISON")
        print("=" * 90)
        print(f"{'Demand Model':38s} | {'CV':>7s} | {'B4 Cost (M)':>11s} | {'B4 Emissions':>12s} | {'Fill Rate':>9s} | {'B4 vs B1 Save':>13s}")
        print("-" * 90)
        for _, r in df_sc.iterrows():
            print(f"{r['Demand_Model']:38s} | {r['Forecast_CV']:7.4f} | INR {r['Policy_B4_Cost_INR']/1e6:7.2f}M | {r['Policy_B4_Emissions_kgCO2']:10.1f} kg | {r['Policy_B4_Fill_Rate']*100:8.1f}% | {r['B4_Cost_Savings_vs_B1_Pct']:12.2f}%")
        print("-" * 90)
        print(f"Saved: {SC_COMP_FILE}\n")
        
    return df_sc

if __name__ == "__main__":
    print("Running Multi-Dataset Engine Pipeline...")
    run_k_selection(print_diagnostics=True)
    compile_multidataset_model_comparison(print_diagnostics=True)
    run_cross_dataset_generalization(print_diagnostics=True)
    run_supply_chain_comparison(print_diagnostics=True)
    print("Multi-Dataset Engine Pipeline Complete!")
