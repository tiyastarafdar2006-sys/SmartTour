"""
Machine Learning and Deep Learning Predictors for Sustainable Tourism Potential (STP)
====================================================================================
Implements Plain (X) and Hybrid (X + K-Means cluster) models for STP regression:
  1. Baselines: Global-Train-Mean, Site-Mean, Linear Regression
  2. Tree Ensembles: Random Forest, Extra Trees, Gradient Boosting
  3. PyTorch Deep ANN: 64->32->1 and 128->64->32->1 with early stopping
  4. PyTorch LSTM: Feature-sequence (non-temporal) LSTM with grouped feature ordering
  5. Classifiers: Random Forest and MLP classifiers for STP categories (Low/Mod/High)

Strict Evaluation Protocol:
  - All scalers, K-Means clusterers, and neural network weights are fitted
    exclusively on the training split.
  - Test set inputs are strictly transformed with train parameters.
  - Derived Score (100 - MAPE) is omitted; accuracy is reserved strictly for classification.
"""

import math
import random
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_COLS_DEFAULT = [
    "Elevation", "Slope", "Temperature", "Humidity", "Wind Speed",
    "Population_Density", "Attraction_Score", "Distance_to_Nearest_attraction",
    "Road_Proximity", "Infrastructure_Score", "Social_Media_Activity",
    "Sentiment_Score", "Crowd_Density(yearly)"
]

# Fixed grouped order for Feature-Sequence LSTM (T, C, I, R, M, W)
LSTM_FEATURE_ORDER = [
    "Elevation", "Slope",                                     # T: Terrain
    "Distance_to_Nearest_attraction", "Attraction_Score",     # C: Clustering
    "Infrastructure_Score",                                   # I: Infrastructure
    "Road_Proximity", "Population_Density",                   # R: Accessibility
    "Crowd_Density(yearly)", "Social_Media_Activity", "Sentiment_Score", # M: Crowdsensing
    "Temperature", "Humidity", "Wind Speed"                   # W: Weather comfort
]


def set_seed(seed: int = 42) -> None:
    """Sets deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_best_k(
    X_train_s: np.ndarray,
    k_range: range = range(2, 7),
    random_state: int = 42
) -> Tuple[int, Dict[int, float], Dict[int, float]]:
    """
    Selects optimal number of clusters K based on Silhouette score over train split.
    Returns (best_k, silhouette_dict, inertia_dict).
    """
    sil_scores = {}
    inertias = {}
    best_k = 2
    best_sil = -1.0

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_train_s)
        sil = float(silhouette_score(X_train_s, labels))
        sil_scores[k] = sil
        inertias[k] = float(km.inertia_)
        if sil > best_sil:
            best_sil = sil
            best_k = k

    return best_k, sil_scores, inertias


# ==============================================================================
# BASELINES
# ==============================================================================

class GlobalMeanBaseline(BaseEstimator, RegressorMixin):
    """Predicts the scalar global mean of the training target."""
    def __init__(self):
        self.mean_val_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GlobalMeanBaseline":
        self.mean_val_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_val_, dtype=float)


class SiteMeanBaseline(BaseEstimator, RegressorMixin):
    """
    Predicts site-specific target mean from training set.
    For previously unseen sites (out-of-site transfer), falls back to global mean.
    """
    def __init__(self):
        self.site_means_: Dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, sites_train: np.ndarray, y: np.ndarray) -> "SiteMeanBaseline":
        self.global_mean_ = float(np.mean(y))
        df_tmp = pd.DataFrame({"site": sites_train, "y": y})
        self.site_means_ = df_tmp.groupby("site")["y"].mean().to_dict()
        return self

    def predict(self, sites_test: np.ndarray) -> np.ndarray:
        preds = np.array([self.site_means_.get(s, self.global_mean_) for s in sites_test], dtype=float)
        return preds


# ==============================================================================
# PYTORCH NEURAL NETWORKS (ANN & LSTM)
# ==============================================================================

class PyTorchANNModel(nn.Module):
    """Configurable Feed-Forward ANN for tabular STP regression."""
    def __init__(self, in_features: int, arch_type: str = "64->32->1", dropout_rate: float = 0.15):
        super().__init__()
        self.arch_type = arch_type
        if arch_type == "64->32->1":
            self.net = nn.Sequential(
                nn.Linear(in_features, 64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(32, 1)
            )
        elif arch_type == "128->64->32->1":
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
        else:
            raise ValueError(f"Unknown ANN arch_type: {arch_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PyTorchLSTMModel(nn.Module):
    """
    Feature-Sequence (Non-Temporal) LSTM Regressor.
    Prominent Note: SmartTour dataset has no temporal timestamp column.
    Sequences represent deterministic grouped feature progression (T -> C -> I -> R -> M -> W).
    """
    def __init__(self, step_dim: int, hidden_dim: int = 32, num_layers: int = 1, dropout_rate: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=step_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len=13, step_dim)
        out, (h_n, _) = self.lstm(x)
        # Use final step hidden state
        last_hidden = h_n[-1]
        preds = self.fc(last_hidden)
        return preds


def train_torch_regressor(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_split: float = 0.15,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 0.002,
    patience: int = 15,
    seed: int = 42,
    is_lstm: bool = False
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Trains PyTorch regressor with early stopping on an internal validation split.
    Validation data is carved strictly out of the training fold.
    """
    set_seed(seed)
    device = torch.device("cpu")
    model.to(device)

    n_samples = len(X_train)
    n_val = max(16, int(n_samples * val_split))
    indices = np.random.default_rng(seed).permutation(n_samples)
    val_idx, tr_idx = indices[:n_val], indices[n_val:]

    X_tr_sub, y_tr_sub = X_train[tr_idx], y_train[tr_idx]
    X_val_sub, y_val_sub = X_train[val_idx], y_train[val_idx]

    # Convert to Tensors
    if is_lstm:
        # X is (N, seq_len, step_dim)
        x_tr_t = torch.tensor(X_tr_sub, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr_sub, dtype=torch.float32).unsqueeze(1)
        x_val_t = torch.tensor(X_val_sub, dtype=torch.float32).to(device)
        y_val_t = torch.tensor(y_val_sub, dtype=torch.float32).unsqueeze(1).to(device)
    else:
        # X is (N, in_features)
        x_tr_t = torch.tensor(X_tr_sub, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr_sub, dtype=torch.float32).unsqueeze(1)
        x_val_t = torch.tensor(X_val_sub, dtype=torch.float32).to(device)
        y_val_t = torch.tensor(y_val_sub, dtype=torch.float32).unsqueeze(1).to(device)

    dataset = TensorDataset(x_tr_t, y_tr_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None
    patience_cnt = 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = loss_fn(preds, by)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_preds = model(x_val_t)
            val_loss = float(loss_fn(val_preds, y_val_t).item())

        train_loss = float(np.mean(losses))
        history.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return model, history


# ==============================================================================
# UNIFIED REGRESSOR CLASSES (PLAIN & HYBRID)
# ==============================================================================

class PlainLinearRegression(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainLinearRegression":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridLinearRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, seed: int = 42):
        self.k = k
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = LinearRegression()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridLinearRegression":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainRidgeRegression":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, alpha: float = 1.0, seed: int = 42):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridRidgeRegression":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainRandomForest(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = 12, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainRandomForest":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridRandomForest(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, n_estimators: int = 100, max_depth: Optional[int] = 12, seed: int = 42):
        self.k = k
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridRandomForest":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainRidgeRegression":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, alpha: float = 1.0, seed: int = 42):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridRidgeRegression":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainExtraTrees(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = 12, seed: int = 42):
        self.seed = seed
        self.model = ExtraTreesRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainExtraTrees":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridExtraTrees(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, n_estimators: int = 100, max_depth: Optional[int] = 12, seed: int = 42):
        self.k = k
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = ExtraTreesRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridExtraTrees":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainRidgeRegression":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, alpha: float = 1.0, seed: int = 42):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridRidgeRegression":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainGradientBoosting(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators: int = 100, max_depth: int = 4, lr: float = 0.05, seed: int = 42):
        self.seed = seed
        self.model = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr, random_state=seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainGradientBoosting":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridGradientBoosting(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, n_estimators: int = 100, max_depth: int = 4, lr: float = 0.05, seed: int = 42):
        self.k = k
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr, random_state=seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridGradientBoosting":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainRidgeRegression":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class HybridRidgeRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, alpha: float = 1.0, seed: int = 42):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridRidgeRegression":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.fit(X_hyb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        return self.model.predict(X_hyb)


class PlainANNRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, arch_type: str = "64->32->1", epochs: int = 120, lr: float = 0.002, seed: int = 42):
        self.arch_type = arch_type
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model: Optional[PyTorchANNModel] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainANNRegressor":
        in_dim = X.shape[1]
        self.model = PyTorchANNModel(in_features=in_dim, arch_type=self.arch_type)
        self.model, _ = train_torch_regressor(
            self.model, X, y, epochs=self.epochs, lr=self.lr, seed=self.seed, is_lstm=False
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X, dtype=torch.float32)
            preds = self.model(x_t).cpu().numpy().flatten()
        return preds


class HybridANNRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, k: int = 2, arch_type: str = "64->32->1", epochs: int = 120, lr: float = 0.002, seed: int = 42):
        self.k = k
        self.arch_type = arch_type
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model: Optional[PyTorchANNModel] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridANNRegressor":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])

        in_dim = X_hyb.shape[1]
        self.model = PyTorchANNModel(in_features=in_dim, arch_type=self.arch_type)
        self.model, _ = train_torch_regressor(
            self.model, X_hyb, y, epochs=self.epochs, lr=self.lr, seed=self.seed, is_lstm=False
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_hyb = np.hstack([X, cl_ohe])
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_hyb, dtype=torch.float32)
            preds = self.model(x_t).cpu().numpy().flatten()
        return preds


class PlainLSTMRegressor(BaseEstimator, RegressorMixin):
    """
    LSTM (feature-sequence, non-temporal) Regressor.
    Prominent Note: SmartTour dataset has no temporal timestamp column.
    Sequences represent deterministic grouped feature progression (T -> C -> I -> R -> M -> W).
    """
    def __init__(self, hidden_dim: int = 32, epochs: int = 120, lr: float = 0.002, seed: int = 42):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model: Optional[PyTorchLSTMModel] = None

    def _to_sequence(self, X: np.ndarray) -> np.ndarray:
        # X: (N, 13) -> (N, 13, 1)
        return X[:, :, np.newaxis]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainLSTMRegressor":
        X_seq = self._to_sequence(X)
        self.model = PyTorchLSTMModel(step_dim=1, hidden_dim=self.hidden_dim)
        self.model, _ = train_torch_regressor(
            self.model, X_seq, y, epochs=self.epochs, lr=self.lr, seed=self.seed, is_lstm=True
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_seq = self._to_sequence(X)
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_seq, dtype=torch.float32)
            preds = self.model(x_t).cpu().numpy().flatten()
        return preds


class HybridLSTMRegressor(BaseEstimator, RegressorMixin):
    """
    Hybrid K-Means + LSTM (feature-sequence, non-temporal) Regressor.
    Prominent Note: SmartTour dataset has no temporal timestamp column.
    One-hot cluster vector is appended to each step of the feature sequence.
    """
    def __init__(self, k: int = 2, hidden_dim: int = 32, epochs: int = 120, lr: float = 0.002, seed: int = 42):
        self.k = k
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.model: Optional[PyTorchLSTMModel] = None

    def _to_sequence(self, X: np.ndarray, cl_ohe: np.ndarray) -> np.ndarray:
        # X: (N, 13), cl_ohe: (N, K)
        # Result: (N, 13, 1 + K)
        N, seq_len = X.shape
        cl_repeated = np.repeat(cl_ohe[:, np.newaxis, :], seq_len, axis=1) # (N, 13, K)
        feat_expanded = X[:, :, np.newaxis]                                # (N, 13, 1)
        return np.concatenate([feat_expanded, cl_repeated], axis=2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridLSTMRegressor":
        cl = self.kmeans.fit_predict(X)
        cl_ohe = self.ohe.fit_transform(cl.reshape(-1, 1))
        X_seq = self._to_sequence(X, cl_ohe)
        step_dim = X_seq.shape[2] # 1 + K

        self.model = PyTorchLSTMModel(step_dim=step_dim, hidden_dim=self.hidden_dim)
        self.model, _ = train_torch_regressor(
            self.model, X_seq, y, epochs=self.epochs, lr=self.lr, seed=self.seed, is_lstm=True
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cl = self.kmeans.predict(X)
        cl_ohe = self.ohe.transform(cl.reshape(-1, 1))
        X_seq = self._to_sequence(X, cl_ohe)
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_seq, dtype=torch.float32)
            preds = self.model(x_t).cpu().numpy().flatten()
        return preds


# ==============================================================================
# CLASSIFIERS (STP CLASS: LOW / MODERATE / HIGH)
# ==============================================================================

class STPClassifiers:
    """Wrapper for training and benchmarking RandomForest and MLP classifiers on STP classes."""
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rf_clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        self.mlp_clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed)

    def fit(self, X_train: np.ndarray, y_class_train: np.ndarray) -> "STPClassifiers":
        self.rf_clf.fit(X_train, y_class_train)
        self.mlp_clf.fit(X_train, y_class_train)
        return self

    def predict(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rf_preds = self.rf_clf.predict(X_test)
        mlp_preds = self.mlp_clf.predict(X_test)
        return rf_preds, mlp_preds

