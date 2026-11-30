"""Evaluate a Ridge + Extra Trees blend without K-Means features."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import train_federated_model


ROOT = Path(__file__).resolve().parent
MODEL_RESULTS = ROOT / "models"
BASELINE_PATH = MODEL_RESULTS / "hybrid_model_comparison.csv"
CV_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_no_kmeans_cv.csv"
COMPARISON_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_no_kmeans_comparison.csv"
PREDICTIONS_OUTPUT = MODEL_RESULTS / "smarttour_ridge_extra_trees_no_kmeans_predictions.csv"

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
EXTRA_TREES_CONFIGS = [
    {"n_estimators": n_estimators, "min_samples_leaf": leaf}
    for n_estimators, leaf in itertools.product((300, 500), (1, 2))
]
RIDGE_WEIGHTS = np.linspace(0.1, 0.9, 9)


def prepare_cv_folds(
    x: np.ndarray,
    y: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    prepared = []
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, valid_idx in splitter.split(x):
        scaler = StandardScaler().fit(x[train_idx])
        prepared.append(
            (
                scaler.transform(x[train_idx]),
                scaler.transform(x[valid_idx]),
                y[train_idx],
                y[valid_idx],
            )
        )
    return prepared


def select_blend(
    prepared_folds: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> tuple[dict[str, int], float, float, pd.DataFrame]:
    y_oof = np.concatenate([fold[3] for fold in prepared_folds])
    ridge_predictions_by_alpha = {}

    for alpha in RIDGE_ALPHAS:
        fold_predictions = []
        for x_train, x_valid, y_train, _ in prepared_folds:
            model = Ridge(alpha=alpha).fit(x_train, y_train)
            fold_predictions.append(model.predict(x_valid))
        ridge_predictions_by_alpha[alpha] = np.concatenate(fold_predictions)

    records = []
    for config in EXTRA_TREES_CONFIGS:
        fold_predictions = []
        for x_train, x_valid, y_train, _ in prepared_folds:
            model = ExtraTreesRegressor(
                **config,
                max_features=1.0,
                random_state=42,
                n_jobs=-1,
            ).fit(x_train, y_train)
            fold_predictions.append(model.predict(x_valid))
        extra_trees_predictions = np.concatenate(fold_predictions)

        for alpha, ridge_predictions in ridge_predictions_by_alpha.items():
            for ridge_weight in RIDGE_WEIGHTS:
                predictions = (
                    ridge_weight * ridge_predictions
                    + (1.0 - ridge_weight) * extra_trees_predictions
                )
                record = {
                    "ridge_alpha": alpha,
                    **config,
                    "ridge_weight": float(ridge_weight),
                    "extra_trees_weight": float(1.0 - ridge_weight),
                    "OOF_RMSE": float(
                        mean_squared_error(y_oof, predictions) ** 0.5
                    ),
                }
                records.append(record)

    cv_results = pd.DataFrame(records).sort_values("OOF_RMSE").reset_index(drop=True)
    best = cv_results.iloc[0]
    return (
        {
            "n_estimators": int(best["n_estimators"]),
            "min_samples_leaf": int(best["min_samples_leaf"]),
        },
        float(best["ridge_alpha"]),
        float(best["ridge_weight"]),
        cv_results,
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

    ridge = Ridge(alpha=ridge_alpha).fit(x_train_scaled, y_train)
    extra_trees = ExtraTreesRegressor(
        **et_params,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    ).fit(x_train_scaled, y_train)
    predictions = (
        ridge_weight * ridge.predict(x_test_scaled)
        + (1.0 - ridge_weight) * extra_trees.predict(x_test_scaled)
    )

    denominator = np.where(np.abs(y_test) < 1e-6, 1.0, np.abs(y_test))
    mape = float(np.mean(np.abs((y_test - predictions) / denominator)) * 100)
    hybrid_row = {
        "Model": "Ridge + Extra Trees (No K-Means)",
        "Paradigm": "Centralized Hybrid (CV-weighted Ridge/Extra Trees blend; no clustering)",
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
        "MAPE": mape,
        "Derived Score (100 - MAPE)": 100.0 - mape,
        "Selection Status": "New no-K-Means experiment; blend and parameters selected by training-only 5-fold CV",
        "CV_RMSE": float(cv_results.loc[0, "OOF_RMSE"]),
        "Ridge_Weight": ridge_weight,
        "Extra_Trees_Weight": 1.0 - ridge_weight,
        "Ridge_Alpha": ridge_alpha,
        "Extra_Trees_Parameters": str(et_params),
    }

    baselines = pd.read_csv(BASELINE_PATH)
    for column in (
        "CV_RMSE",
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
    print("Clustering: none")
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
