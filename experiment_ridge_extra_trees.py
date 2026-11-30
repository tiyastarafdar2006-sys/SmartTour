"""Evaluate a training-CV-weighted Ridge + Extra Trees hybrid."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import train_federated_model


ROOT = Path(__file__).resolve().parent
MODEL_RESULTS = ROOT / "models"
BASELINE_PATH = MODEL_RESULTS / "hybrid_model_comparison.csv"
CV_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_cv.csv"
COMPARISON_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_comparison.csv"
PREDICTIONS_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_predictions.csv"

K_VALUES = range(2, 7)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
EXTRA_TREES_CONFIGS = [
    {"n_estimators": n_estimators, "min_samples_leaf": leaf}
    for n_estimators, leaf in itertools.product((300, 500), (1, 2))
]
RIDGE_WEIGHTS = np.linspace(0.1, 0.9, 9)


def choose_kmeans(x_train: np.ndarray, sample_size: int | None = None) -> KMeans:
    """Choose K using silhouette scores from the supplied training fold only."""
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
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    prepared = []
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, valid_idx in splitter.split(x):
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


def select_blend(
    prepared_folds: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> tuple[dict[str, float | int], float, float, pd.DataFrame]:
    y_oof = np.concatenate([fold[3] for fold in prepared_folds])
    best = None
    records = []

    ridge_predictions_by_alpha = {}
    for alpha in RIDGE_ALPHAS:
        ridge_oof = []
        for x_train, x_valid, y_train, _ in prepared_folds:
            model = Ridge(alpha=alpha).fit(x_train, y_train)
            ridge_oof.append(model.predict(x_valid))
        ridge_predictions_by_alpha[alpha] = np.concatenate(ridge_oof)

    for config in EXTRA_TREES_CONFIGS:
        extra_trees_oof = []
        for x_train, x_valid, y_train, _ in prepared_folds:
            model = ExtraTreesRegressor(
                **config,
                max_features=1.0,
                random_state=42,
                n_jobs=-1,
            ).fit(x_train, y_train)
            extra_trees_oof.append(model.predict(x_valid))
        extra_trees_predictions = np.concatenate(extra_trees_oof)

        for alpha, ridge_predictions in ridge_predictions_by_alpha.items():
            for ridge_weight in RIDGE_WEIGHTS:
                predictions = (
                    ridge_weight * ridge_predictions
                    + (1.0 - ridge_weight) * extra_trees_predictions
                )
                rmse = mean_squared_error(y_oof, predictions) ** 0.5
                record = {
                    "ridge_alpha": alpha,
                    **config,
                    "ridge_weight": float(ridge_weight),
                    "extra_trees_weight": float(1.0 - ridge_weight),
                    "OOF_RMSE": float(rmse),
                }
                records.append(record)
                if best is None or rmse < best["OOF_RMSE"]:
                    best = record

    if best is None:
        raise RuntimeError("Cross-validation did not produce a Ridge/Extra Trees blend.")
    params = {
        "n_estimators": int(best["n_estimators"]),
        "min_samples_leaf": int(best["min_samples_leaf"]),
    }
    return (
        params,
        float(best["ridge_alpha"]),
        float(best["ridge_weight"]),
        pd.DataFrame(records).sort_values("OOF_RMSE").reset_index(drop=True),
    )


def main() -> None:
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(f"Existing benchmark results not found: {BASELINE_PATH}")

    data = train_federated_model.load_and_preprocess_data()
    x_train = np.asarray(data["X_train"], dtype=float)
    y_train = np.asarray(data["y_train"], dtype=float)
    x_test = np.asarray(data["X_test"], dtype=float)
    y_test = np.asarray(data["y_test"], dtype=float)

    prepared_folds = prepare_cv_folds(x_train, y_train)
    et_params, ridge_alpha, ridge_weight, cv_results = select_blend(prepared_folds)
    cv_results.to_csv(CV_OUTPUT, index=False)

    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    kmeans = choose_kmeans(x_train_scaled)
    x_train_hybrid, x_test_hybrid = augment_with_clusters(
        kmeans, x_train_scaled, x_test_scaled
    )

    ridge = Ridge(alpha=ridge_alpha).fit(x_train_hybrid, y_train)
    extra_trees = ExtraTreesRegressor(
        **et_params,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    ).fit(x_train_hybrid, y_train)
    predictions = (
        ridge_weight * ridge.predict(x_test_hybrid)
        + (1.0 - ridge_weight) * extra_trees.predict(x_test_hybrid)
    )

    denominator = np.where(np.abs(y_test) < 1e-6, 1.0, np.abs(y_test))
    mape = float(np.mean(np.abs((y_test - predictions) / denominator)) * 100)
    hybrid_row = {
        "Model": "K-Means + Ridge + Extra Trees",
        "Paradigm": "Centralized Hybrid (CV-weighted Ridge/Extra Trees blend)",
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
        "MAPE": mape,
        "Derived Score (100 - MAPE)": 100.0 - mape,
        "Selection Status": "New experiment; blend and parameters selected by training-only 5-fold CV",
        "CV_RMSE": float(cv_results.loc[0, "OOF_RMSE"]),
        "Selected_K": kmeans.n_clusters,
        "Ridge_Weight": ridge_weight,
        "Extra_Trees_Weight": 1.0 - ridge_weight,
        "Ridge_Alpha": ridge_alpha,
        "Extra_Trees_Parameters": str(et_params),
    }

    baselines = pd.read_csv(BASELINE_PATH)
    for column in (
        "CV_RMSE",
        "Selected_K",
        "Ridge_Weight",
        "Extra_Trees_Weight",
        "Ridge_Alpha",
        "Extra_Trees_Parameters",
    ):
        baselines[column] = np.nan if column != "Extra_Trees_Parameters" else ""
    comparison = pd.concat(
        (baselines, pd.DataFrame([hybrid_row])),
        ignore_index=True,
        sort=False,
    ).sort_values("RMSE").reset_index(drop=True)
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
    print(
        f"Selected blend weights: Ridge={ridge_weight:.2f}, "
        f"Extra Trees={1.0 - ridge_weight:.2f}"
    )
    print(f"Selected Ridge alpha: {ridge_alpha}")
    print(f"Selected Extra Trees parameters: {et_params}")
    print(f"Training OOF RMSE: {hybrid_row['CV_RMSE']:.2f}")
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
