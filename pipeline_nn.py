"""
SmartTour: Pipeline Neural Network Regression Engine
=========================================================
Implements Phase 10 & Phase 11:
  - PyTorch-based Deep Dense Neural Network architectures:
      NN-1: 64 -> 32 -> 1
      NN-2: 128 -> 64 -> 32 -> 1 (Deep Baseline)
      NN-3: 128 -> 64 -> 32 -> 16 -> 1 (Ultra-Deep Representation)
  - Input StandardScaler + Dense Layers + ReLU + Dropout
  - Adam Optimizer + MSE Loss + Early Stopping (Patience = 15)
  - Validation split strictly from training data (no test data in validation/early stopping)
  - Architecture search evaluated via training validation set
  - Single evaluation of selected best model on held-out test set (N=410)
  - Model artifacts and training history saved to models/
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import train_federated_model
import hybrid_models

MODELS_DIR = os.path.join(os.path.abspath("."), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_NN_FILE = os.path.join(MODELS_DIR, "pipeline_nn_waterfall.pt")
HISTORY_NN_FILE = os.path.join(MODELS_DIR, "pipeline_nn_training_history_waterfall.csv")
ARCH_COMP_FILE = os.path.join(MODELS_DIR, "pipeline_nn_architecture_comparison.csv")

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calculate_mape(y_true, y_pred):
    denom = np.where(np.abs(y_true) < 1e-6, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

# ------------------------------------------------------------------------------
# NEURAL NETWORK ARCHITECTURES (Phase 10 & 11)
# ------------------------------------------------------------------------------
class TourismNN(nn.Module):
    def __init__(self, in_features, arch_type="NN-2", dropout_rate=0.2):
        super().__init__()
        self.arch_type = arch_type
        
        if arch_type == "NN-1":
            # 64 -> 32 -> 1 (Selected Optimal Architecture via Train Validation RMSE)
            self.net = nn.Sequential(
                nn.Linear(in_features, 64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(32, 1)
            )
        elif arch_type == "NN-2":
            # 128 -> 64 -> 32 -> 1 (Deeper Baseline Architecture)
            self.net = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(32, 1)
            )
        elif arch_type == "NN-3":
            # 128 -> 64 -> 32 -> 16 -> 1
            self.net = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1)
            )
        else:
            raise ValueError(f"Unknown architecture type: {arch_type}")
            
    def forward(self, x):
        return self.net(x)

def train_neural_network(model, X_tr, y_tr, X_val=None, y_val=None,
                         epochs=200, batch_size=32, lr=0.001, patience=15):
    """
    Trains PyTorch neural network. If X_val is provided, monitors validation loss
    with early stopping. If X_val is None, trains for the specified number of epochs.
    Train MAE is computed every 5 epochs (and final epoch) to optimize training speed.
    """
    set_seed(42)
    device = torch.device("cpu")
    model.to(device)
    
    # Scale target for numerical stability during backprop
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr))
    if y_std < 1e-6: y_std = 1.0
    
    y_tr_scaled = (y_tr - y_mean) / y_std
    
    train_dataset = TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                                  torch.tensor(y_tr_scaled, dtype=torch.float32).unsqueeze(1))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    has_val = (X_val is not None) and (y_val is not None)
    if has_val:
        y_val_scaled = (y_val - y_mean) / y_std
        val_x_t = torch.tensor(X_val, dtype=torch.float32).to(device)
        val_y_t = torch.tensor(y_val_scaled, dtype=torch.float32).unsqueeze(1).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    
    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    history = []
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            
        train_loss = float(np.mean(train_losses))
        
        # Validation / MAE Evaluation
        model.eval()
        with torch.no_grad():
            if has_val:
                val_preds_scaled = model(val_x_t)
                val_loss = float(loss_fn(val_preds_scaled, val_y_t).item())
                val_preds_orig = val_preds_scaled.cpu().numpy().flatten() * y_std + y_mean
                val_mae = float(mean_absolute_error(y_val, val_preds_orig))
            else:
                val_loss = float(train_loss)
                val_mae = 0.0

            # Compute train MAE only every 5 epochs or final epoch to speed up training
            if epoch % 5 == 0 or epoch == epochs or epoch == 1:
                train_preds_scaled = model(torch.tensor(X_tr, dtype=torch.float32).to(device))
                train_preds_orig = train_preds_scaled.cpu().numpy().flatten() * y_std + y_mean
                train_mae = float(mean_absolute_error(y_tr, train_preds_orig))
            else:
                train_mae = history[-1]["train_mae"] if history else val_mae
            
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_mae": train_mae,
            "val_mae": val_mae
        })
        
        # Early stopping logic (only when validation set is provided)
        if has_val:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
                
    if has_val and best_weights is not None:
        model.load_state_dict(best_weights)
        
    df_history = pd.DataFrame(history)
    return model, df_history, (y_mean, y_std)

def predict_nn(model, X, target_scaler_params):
    """Generates unscaled continuous predictions."""
    y_mean, y_std = target_scaler_params
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32)
        preds_scaled = model(x_t).cpu().numpy().flatten()
    return preds_scaled * y_std + y_mean

# ------------------------------------------------------------------------------
# ARCHITECTURE EXPLORATION & BENCHMARKING (Phase 11 & Phase 10)
# ------------------------------------------------------------------------------
def evaluate_pipeline_nn(print_diagnostics=True):
    """
    Executes Phase 10 & 11:
      1. Loads stratified training data (N=1,600) and held-out test data (N=410).
      2. Creates 80/20 train/validation split strictly from training data for architecture selection.
      3. Tests NN-1, NN-2, NN-3 on validation split.
      4. Selects best architecture via validation metrics.
      5. Retrains selected NN on full training set (with early stopping).
      6. Evaluates ONCE on the held-out test set (N=410).
      7. Saves model checkpoint, history, and comparison tables.
    """
    set_seed(42)
    data = train_federated_model.load_and_preprocess_data()
    X_train_s = data['X_train_s']
    y_train = data['y_train']
    X_test_s = data['X_test_s']
    y_test = data['y_test']
    site_test = data['site_test']
    feature_cols = train_federated_model.FEATURE_COLS
    
    # Load K-Means clustering (K=2) from hybrid model pipeline
    with open(hybrid_models.MODEL_RF_FILE, "rb") as f:
        rf_pkg = pickle.load(f)
    kmeans = rf_pkg["kmeans"]
    ohe = rf_pkg["encoder"]
    
    train_clusters = kmeans.predict(X_train_s)
    test_clusters = kmeans.predict(X_test_s)
    train_cluster_ohe = ohe.transform(train_clusters.reshape(-1, 1))
    test_cluster_ohe = ohe.transform(test_clusters.reshape(-1, 1))
    
    X_train_hybrid = np.hstack([X_train_s, train_cluster_ohe])
    X_test_hybrid = np.hstack([X_test_s, test_cluster_ohe])
    
    in_features = X_train_hybrid.shape[1]
    
    # --------------------------------------------------------------------------
    # Split Training Data strictly into Train_sub (80%) and Val (20%)
    # --------------------------------------------------------------------------
    X_tr_sub, X_val, y_tr_sub, y_val = train_test_split(
        X_train_hybrid, y_train, test_size=0.20, random_state=42
    )
    
    if print_diagnostics:
        print("=" * 80)
        print("PHASE 10 & 11: PIPELINE NEURAL NETWORK ARCHITECTURE SEARCH & BENCHMARK")
        print("=" * 80)
        print(f"  * Total Train Samples : {len(y_train)} (1,280 Train-sub / 320 Val for architecture search)")
        print(f"  * Held-Out Test Set   : {len(y_test)} (Evaluated ONCE after model selection)")
        print(f"  * Input Features      : {in_features} (12 standardized vars + 2 cluster indicators)")

    arch_records = []
    trained_candidates = {}
    
    # Test architectures: NN-1, NN-2, NN-3
    for arch_name in ["NN-1", "NN-2", "NN-3"]:
        model_candidate = TourismNN(in_features=in_features, arch_type=arch_name, dropout_rate=0.2)
        model_trained, hist_df, y_scaler = train_neural_network(
            model_candidate, X_tr_sub, y_tr_sub, X_val, y_val,
            epochs=200, batch_size=32, lr=0.001, patience=15
        )
        val_preds = predict_nn(model_trained, X_val, y_scaler)
        
        val_mae = mean_absolute_error(y_val, val_preds)
        val_rmse = root_mean_squared_error(y_val, val_preds)
        val_r2 = r2_score(y_val, val_preds)
        val_mape = calculate_mape(y_val, val_preds)
        val_der = 100.0 - val_mape
        
        arch_records.append({
            "Architecture": arch_name,
            "Layer_Structure": "64->32->1" if arch_name == "NN-1" else ("128->64->32->1" if arch_name == "NN-2" else "128->64->32->16->1"),
            "Val_MAE": float(val_mae),
            "Val_RMSE": float(val_rmse),
            "Val_R2": float(val_r2),
            "Val_MAPE": float(val_mape),
            "Val_Derived_Score": float(val_der)
        })
        trained_candidates[arch_name] = (model_trained, hist_df, y_scaler)
        
    df_arch_comp = pd.DataFrame(arch_records)
    df_arch_comp.to_csv(ARCH_COMP_FILE, index=False)
    
    # Select best architecture by validation RMSE on training data
    best_arch_row = df_arch_comp.sort_values(by="Val_RMSE").iloc[0]
    best_arch_name = best_arch_row["Architecture"]
    
    if print_diagnostics:
        print("\n[PHASE 11: ARCHITECTURE COMPARISON (TRAIN VALIDATION ONLY)]")
        print("-" * 80)
        print(f"{'Architecture':14s} | {'Structure':20s} | {'Val MAE':>10s} | {'Val RMSE':>10s} | {'Val R²':>8s} | {'Val MAPE':>10s}")
        print("-" * 80)
        for _, r in df_arch_comp.iterrows():
            mark = " <-- OPTIMAL (Selected)" if r["Architecture"] == best_arch_name else ""
            print(f"{r['Architecture']:14s} | {r['Layer_Structure']:20s} | {r['Val_MAE']:10.2f} | {r['Val_RMSE']:10.2f} | {r['Val_R2']:8.4f} | {r['Val_MAPE']:9.2f}%{mark}")
        print("-" * 80)
        print(f"Selected Architecture: {best_arch_name} based on lowest validation RMSE.")

    # --------------------------------------------------------------------------
    # Final Model Training on Full Training Set (N=1,600)
    # --------------------------------------------------------------------------
    best_hist = trained_candidates[best_arch_name][1]
    best_epoch = int(best_hist["val_loss"].idxmin() + 1)
    if print_diagnostics:
        print(f"\n[RETRAINING FINAL MODEL ON FULL TRAINING SET (N={len(y_train)})]")
        print(f"  * Architecture : {best_arch_name}")
        print(f"  * Best Epochs  : {best_epoch} (determined from validation loss minimum)")
    final_model = TourismNN(in_features=in_features, arch_type=best_arch_name, dropout_rate=0.2)
    final_model, final_history, final_y_scaler = train_neural_network(
        final_model, X_train_hybrid, y_train, X_val=None, y_val=None,
        epochs=best_epoch, batch_size=32, lr=0.001
    )
    final_history.to_csv(HISTORY_NN_FILE, index=False)
    
    # Evaluate ONCE on the held-out test set (N=410)
    test_preds = predict_nn(final_model, X_test_hybrid, final_y_scaler)
    
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_rmse = float(root_mean_squared_error(y_test, test_preds))
    test_r2 = float(r2_score(y_test, test_preds))
    test_mape = float(calculate_mape(y_test, test_preds))
    test_derived = float(100.0 - test_mape)
    
    nn_test_metrics = {
        "MAE": test_mae,
        "RMSE": test_rmse,
        "R2": test_r2,
        "MAPE": test_mape,
        "Derived_Score": test_derived,
        "Best_Architecture": best_arch_name
    }
    
    # Save Model Weights & Package
    nn_package = {
        "model_type": "Pipeline_Neural_Network",
        "framework": "PyTorch",
        "architecture_name": best_arch_name,
        "state_dict": final_model.state_dict(),
        "in_features": in_features,
        "target_scaler_params": final_y_scaler,
        "feature_names": feature_cols,
        "target_name": train_federated_model.TARGET_COL,
        "metrics": nn_test_metrics,
        "history": final_history.to_dict(orient="records")
    }
    torch.save(nn_package, MODEL_NN_FILE)
    
    if print_diagnostics:
        print("\n[FINAL PIPELINE NN TEST SET EVALUATION (Held-Out Test Set, N=410)]")
        print("-" * 80)
        print(f"  * Selected NN Architecture   : {best_arch_name}")
        print(f"  * Held-Out Test MAE          : {test_mae:10.2f}")
        print(f"  * Held-Out Test RMSE         : {test_rmse:10.2f}")
        print(f"  * Held-Out Test R²           : {test_r2:10.4f}")
        print(f"  * Held-Out Test MAPE         : {test_mape:9.2f}%")
        print(f"  * Derived Score (100 - MAPE) : {test_derived:9.2f}%")
        print(f"  * Saved Artifact             : {MODEL_NN_FILE}")
        print(f"  * Training History           : {HISTORY_NN_FILE}")
        print("=" * 80 + "\n")
        
    return nn_test_metrics, df_arch_comp, final_model, test_preds

def predict_site_demand_nn():
    """
    Returns full-site mean demand predictions and CV (forecast error MAPE / 100)
    using the trained Pipeline Neural Network artifact for downstream supply chain modeling.
    """
    if not os.path.exists(MODEL_NN_FILE):
        evaluate_pipeline_nn(print_diagnostics=False)

    pkg = torch.load(MODEL_NN_FILE, weights_only=False)
    
    # Load feature scaler and kmeans clustering parameters from baseline/hybrid artifacts
    with open(hybrid_models.MODEL_RF_FILE, "rb") as f:
        rf_pkg = pickle.load(f)
    
    mu = rf_pkg["scaler_mean"]
    sigma = rf_pkg["scaler_scale"]
    km = rf_pkg["kmeans"]
    ohe = rf_pkg["encoder"]
    feature_cols = rf_pkg["feature_names"]
    
    # Instantiate neural network
    model = TourismNN(in_features=pkg["in_features"], arch_type=pkg["architecture_name"])
    model.load_state_dict(pkg["state_dict"])
    model.eval()
    
    target_scaler_params = pkg["target_scaler_params"]
    
    df = pd.read_csv(train_federated_model.DATASET_PATH)
    site_preds = {}
    for site in df['Name'].unique():
        s_df = df[df['Name'] == site]
        feats = s_df[feature_cols].values
        feats_s = (feats - mu) / sigma
        clusters = km.predict(feats_s)
        clusters_ohe = ohe.transform(clusters.reshape(-1, 1))
        feats_hybrid = np.hstack([feats_s, clusters_ohe])
        preds = predict_nn(model, feats_hybrid, target_scaler_params)
        
        site_preds[site] = {
            "mean_pred": float(np.mean(preds)),
            "std_pred": float(np.std(preds)),
            "median_pred": float(np.median(preds)),
            "min_pred": float(np.min(preds)),
            "max_pred": float(np.max(preds)),
            "source_mean": float(s_df[train_federated_model.TARGET_COL].mean())
        }

    cv = float(pkg["metrics"]["MAPE"] / 100.0)
    return site_preds, cv, pkg["metrics"]

if __name__ == "__main__":
    evaluate_pipeline_nn(print_diagnostics=True)
