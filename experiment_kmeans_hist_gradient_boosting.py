"""Evaluate a new K-Means + HistGradientBoosting hybrid without editing existing pipelines."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import train_federated_model


ROOT = Path(__file__).resolve().parent
MODEL_RESULTS = ROOT / "models"
BASELINE_PATH = MODEL_RESULTS / "hybrid_model_comparison.csv"
CV_OUTPUT = MODEL_RESULTS / "smarttour_kmeans_histgb_cv.csv"
COMPARISON_OUTPUT = MODEL_RESULTS / "smarttour_new_hybrid_comparison.csv"
PREDICTIONS_OUTPUT = MODEL_RESULTS / "smarttour_kmeans_histgb_predictions.csv"

K_VALUES = range(2, 7)
PARAM_GRID = [
    {
        "learning_rate": learning_rate,
        "max_iter": max_iter,
        "max_leaf_nodes": max_leaf_nodes,
        "min_samples_leaf": min_samples_leaf,
        "l2_regularization": 1.0,
    }
    for learning_rate, max_iter, max_leaf_nodes, min_samples_leaf in itertools.product(
        (0.05, 0.1), (100, 200), (15, 31), (20,)
    )
]


def choose_kmeans(x_train: np.ndarray, sample_size: int | None = None) -> KMeans:
    """Choose K by silhouette score, fitting clusters on the given training fold only."""
    from sklearn.metrics import silhouette_score

    best_model = None
    best_score = float("-inf")
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(x_train)
        score = silhouette_score(
            x_train,
            labels,
            sample_size=sample_size,
            random_state=42,
        )
        if score > best_score:
            best_model = model
            best_score = score
    if best_model is None:
        raise RuntimeError("Unable to select a K-Means clustering model.")
    return best_model


def augment_with_clusters(
    kmeans: KMeans,
    x_train: np.ndarray,
    x_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Append one-hot cluster indicators using train-fitted K-Means and encoder."""
    train_labels = kmeans.labels_.reshape(-1, 1)
    valid_labels = kmeans.predict(x_valid).reshape(-1, 1)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    train_encoded = encoder.fit_transform(train_labels)
    valid_encoded = encoder.transform(valid_labels)
    return (
        np.hstack((x_train, train_encoded)),
        np.hstack((x_valid, valid_encoded)),
    )


def prepare_cv_folds(
    x: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    prepared = []
    for train_idx, valid_idx in folds:
        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx])
        x_valid = scaler.transform(x[valid_idx])
        kmeans = choose_kmeans(x_train, sample_size=min(1000, len(x_train)))
        x_train_hybrid, x_valid_hybrid = augment_with_clusters(
            kmeans, x_train, x_valid
        )
        prepared.append(
            (x_train_hybrid, x_valid_hybrid, y[train_idx], y[valid_idx])
        )
    return prepared


def cv_rmse_for_params(
    prepared_folds: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    params: dict[str, float | int],
) -> float:
    scores = []
    for x_train_hybrid, x_valid_hybrid, y_train, y_valid in prepared_folds:
        model = HistGradientBoostingRegressor(
            **params,
            random_state=42,
        )
        model.fit(x_train_hybrid, y_train)
        predictions = model.predict(x_valid_hybrid)
        scores.append(mean_squared_error(y_valid, predictions) ** 0.5)
    return float(np.mean(scores))


def main() -> None:
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(f"Existing benchmark results not found: {BASELINE_PATH}")

    data = train_federated_model.load_and_preprocess_data()
    x_train = np.asarray(data["X_train"], dtype=float)
    y_train = np.asarray(data["y_train"], dtype=float)
    x_test = np.asarray(data["X_test"], dtype=float)
    y_test = np.asarray(data["y_test"], dtype=float)

    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(x_train))
    prepared_folds = prepare_cv_folds(x_train, y_train, folds)
    cv_records = []
    for params in PARAM_GRID:
        cv_records.append(
            {
                **params,
                "CV_RMSE": cv_rmse_for_params(prepared_folds, params),
            }
        )
    cv_results = pd.DataFrame(cv_records).sort_values("CV_RMSE").reset_index(drop=True)
    cv_results.to_csv(CV_OUTPUT, index=False)
    best_params = {
        key: cv_results.loc[0, key].item()
        if isinstance(cv_results.loc[0, key], np.generic)
        else cv_results.loc[0, key]
        for key in PARAM_GRID[0]
    }

    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    kmeans = choose_kmeans(x_train_scaled)
    x_train_hybrid, x_test_hybrid = augment_with_clusters(
        kmeans, x_train_scaled, x_test_scaled
    )
    model = HistGradientBoostingRegressor(**best_params, random_state=42)
    model.fit(x_train_hybrid, y_train)
    predictions = model.predict(x_test_hybrid)

    hybrid_row = {
        "Model": "K-Means + HistGradientBoosting",
        "Paradigm": "Centralized Hybrid (K-Means + Histogram Gradient Boosting)",
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
        "MAPE": float(
            np.mean(
                np.abs(
                    (y_test - predictions)
                    / np.where(np.abs(y_test) < 1e-6, 1.0, np.abs(y_test))
                )
            )
            * 100
        ),
        "Derived Score (100 - MAPE)": 100
        - float(
            np.mean(
                np.abs(
                    (y_test - predictions)
                    / np.where(np.abs(y_test) < 1e-6, 1.0, np.abs(y_test))
                )
            )
            * 100
        ),
        "Selection Status": "New experiment; parameters selected by training-only 5-fold CV",
        "CV_RMSE": cv_results.loc[0, "CV_RMSE"],
        "Selected_K": kmeans.n_clusters,
        "Parameters": str(best_params),
    }

    baselines = pd.read_csv(BASELINE_PATH)
    baselines["CV_RMSE"] = np.nan
    baselines["Selected_K"] = np.nan
    baselines["Parameters"] = ""
    comparison = pd.concat(
        (baselines, pd.DataFrame([hybrid_row])),
        ignore_index=True,
        sort=False,
    )
    comparison = comparison.sort_values("RMSE").reset_index(drop=True)
    comparison.to_csv(COMPARISON_OUTPUT, index=False)
    pd.DataFrame(
        {
            "Actual": y_test,
            "Prediction": predictions,
            "Absolute_Error": np.abs(y_test - predictions),
            "Test_Site": data["site_test"],
        }
    ).to_csv(PREDICTIONS_OUTPUT, index=False)

    best_existing = baselines.sort_values("RMSE").iloc[0]
    print(f"Training/test rows: {len(y_train)}/{len(y_test)}")
    print(f"Selected K: {kmeans.n_clusters}")
    print(f"Selected parameters: {best_params}")
    print(f"Training CV RMSE: {hybrid_row['CV_RMSE']:.2f}")
    print(
        "New model test metrics: "
        f"MAE={hybrid_row['MAE']:.2f}, RMSE={hybrid_row['RMSE']:.2f}, "
        f"R2={hybrid_row['R2']:.4f}, MAPE={hybrid_row['MAPE']:.2f}%"
    )
    print(
        f"Best existing model by test RMSE: {best_existing['Model']} "
        f"(RMSE={best_existing['RMSE']:.2f})"
    )
    print(
        "Result: "
        + (
            "new model improved test RMSE."
            if hybrid_row["RMSE"] < best_existing["RMSE"]
            else "new model did not improve test RMSE."
        )
    )
    print(f"Comparison: {COMPARISON_OUTPUT}")
    print(f"CV search: {CV_OUTPUT}")
    print(f"Predictions: {PREDICTIONS_OUTPUT}")


if __name__ == "__main__":
    main()
