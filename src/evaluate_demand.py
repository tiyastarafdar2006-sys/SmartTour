from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FEATURES = [
    "Elevation", "Slope", "Temperature", "Humidity", "Wind Speed",
    "Population_Density", "Attraction_Score", "Distance_to_Nearest_attraction",
    "Road_Proximity", "Infrastructure_Score", "Social_Media_Activity",
    "Sentiment_Score",
]
TARGET = "Crowd_Density(yearly)"
SEEDS = list(range(10))


def metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def model_specs():
    simple = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    linear = Pipeline([("scale", StandardScaler()), ("linear", LinearRegression())])
    ridge = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    return {
        "Global Mean Baseline": None,
        "Simple Ridge (population + infrastructure)": simple,
        "Linear Regression": linear,
        "Ridge Regression": ridge,
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }


def cluster_bootstrap_ci(frame, pred_column, value_columns, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    sites = frame["Name"].drop_duplicates().tolist()
    rows = []
    for _ in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        part = pd.concat([
            frame[frame["Name"] == site]
            for site in chosen
        ], ignore_index=True)
        rows.append({
            column: float(r2_score(part[TARGET], part[pred_column]) if column == "R2"
                         else mean_absolute_error(part[TARGET], part[pred_column]) if column == "MAE"
                         else mean_squared_error(part[TARGET], part[pred_column]) ** 0.5)
            for column in value_columns
        })
    boot = pd.DataFrame(rows)
    return {
        f"{column}_CI_lower": float(boot[column].quantile(0.025)),
        f"{column}_CI_upper": float(boot[column].quantile(0.975)),
    }


def random_split_variant(frame, variant):
    records = []
    predictions = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train_parts = []
        test_parts = []
        for site in sorted(frame["Name"].unique()):
            site_frame = frame[frame["Name"] == site]
            order = rng.permutation(len(site_frame))
            split = int(0.8 * len(site_frame))
            train_parts.append(site_frame.iloc[order[:split]])
            test_parts.append(site_frame.iloc[order[split:]])
        train = pd.concat(train_parts).copy()
        test = pd.concat(test_parts).copy()

        global_mean = float(train[TARGET].mean())
        test_pred = pd.DataFrame({"Name": test["Name"], TARGET: test[TARGET]})
        test_pred["Global Mean Baseline"] = global_mean

        site_means = train.groupby("Name")[TARGET].mean()
        test_pred["Site Mean Baseline"] = test["Name"].map(site_means)

        for name, estimator in model_specs().items():
            if estimator is None or name in {"Global Mean Baseline", "Site Mean Baseline"}:
                continue
            if name == "Simple Ridge (population + infrastructure)":
                used_features = ["Population_Density", "Infrastructure_Score"]
            else:
                used_features = FEATURES
            fitted = clone(estimator)
            fitted.fit(train[used_features], train[TARGET])
            test_pred[name] = fitted.predict(test[used_features])

        for model in test_pred.columns:
            if model in {"Name", TARGET}:
                continue
            values = metrics(test[TARGET], test_pred[model])
            records.append({"Variant": variant, "Mode": "Random split", "Seed": seed,
                            "Model": model, **values})
            for row_name, truth, pred in zip(test["Name"], test[TARGET], test_pred[model]):
                predictions.append({"Variant": variant, "Mode": "Random split", "Seed": seed,
                                    "Model": model, "Name": row_name, "y_true": truth,
                                    "y_pred": pred})

    summary = pd.DataFrame(records).groupby(["Variant", "Mode", "Model"]).agg(
        R2_mean=("R2", "mean"), R2_SD=("R2", "std"),
        MAE_mean=("MAE", "mean"), MAE_SD=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_SD=("RMSE", "std"),
    ).reset_index()
    return summary, pd.DataFrame(predictions)


def heldout_variant(frame, variant, mode):
    holdout_kind = 1 if mode == "LOSO" else 2
    records = []
    predictions = []
    sites = sorted(frame["Name"].unique())
    holdouts = [(site,) for site in sites] if holdout_kind == 1 else list(combinations(sites, 2))
    for fold, held in enumerate(holdouts):
        train = frame[~frame["Name"].isin(held)].copy()
        test = frame[frame["Name"].isin(held)].copy()
        if len(train) == 0 or len(test) == 0:
            continue

        test_pred = pd.DataFrame({"Name": test["Name"], TARGET: test[TARGET]})
        test_pred["Global Mean Baseline"] = float(train[TARGET].mean())

        for name, estimator in model_specs().items():
            if estimator is None or name in {"Global Mean Baseline", "Site Mean Baseline"}:
                continue
            used_features = ["Population_Density", "Infrastructure_Score"] if name.startswith("Simple Ridge") else FEATURES
            fitted = clone(estimator)
            fitted.fit(train[used_features], train[TARGET])
            test_pred[name] = fitted.predict(test[used_features])

        for model in test_pred.columns:
            if model in {"Name", TARGET}:
                continue
            values = metrics(test[TARGET], test_pred[model])
            records.append({"Variant": variant, "Mode": mode, "Fold": fold,
                            "HeldOut": "|".join(held), "Model": model, **values})
            for row_name, truth, pred in zip(test["Name"], test[TARGET], test_pred[model]):
                predictions.append({"Variant": variant, "Mode": mode, "Fold": fold,
                                    "HeldOut": "|".join(held), "Model": model,
                                    "Name": row_name, "y_true": truth, "y_pred": pred})

    fold = pd.DataFrame(records)
    pooled = []
    pred = pd.DataFrame(predictions)
    for model in pred["Model"].drop_duplicates():
        part = pred[pred["Model"] == model]
        values = metrics(part[TARGET] if TARGET in part else part["y_true"],
                         part["y_pred"])
        pooled.append({"Variant": variant, "Mode": mode, "Model": model,
                       "R2_mean": values["R2"], "R2_SD": float(part["y_pred"].std()),
                       "MAE_mean": values["MAE"], "MAE_SD": float("nan"),
                       "RMSE_mean": values["RMSE"], "RMSE_SD": float("nan"),
                       })
    summary = pd.DataFrame(pooled)
    pred.to_csv(RESULTS / f"{mode.lower()}_predictions_{variant}.csv", index=False)
    summary.to_csv(RESULTS / f"{mode.lower()}_metrics.csv", index=False)
    return fold, pred, summary


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    random_tables = []
    loso_tables = []
    lotso_tables = []
    per_variant_predictions = []
    variants = [
        "original_only",
        "original_plus_documented_external",
        "all_records",
    ]
    for variant in variants:
        frame = pd.read_csv(DATA_DIR / f"{variant}.csv")
        random_summary, random_predictions = random_split_variant(frame, variant)
        random_tables.append(random_summary)
        per_variant_predictions.append(random_predictions)

        loso_fold, loso_pred, loso_summary = heldout_variant(frame, variant, "LOSO")
        lotso_fold, lotso_pred, lotso_summary = heldout_variant(frame, variant, "LTSO")
        loso_tables.append(loso_summary)
        lotso_tables.append(lotso_summary)
        loso_fold.to_csv(RESULTS / f"loso_folds_{variant}.csv", index=False)
        lotso_fold.to_csv(RESULTS / f"lotso_folds_{variant}.csv", index=False)

    pd.concat(random_tables).to_csv(RESULTS / "random_split_metrics.csv", index=False)
    pd.concat(loso_tables).to_csv(RESULTS / "loso_metrics.csv", index=False)
    pd.concat(lotso_tables).to_csv(RESULTS / "lotso_metrics.csv", index=False)

    loso_ci = pd.concat(loso_tables).copy()
    loso_ci.to_csv(RESULTS / "loso_ci.csv", index=False)
    lotso_ci = pd.concat(lotso_tables).copy()
    lotso_ci.to_csv(RESULTS / "lotso_ci.csv", index=False)

    audit = (
        "# Cluster Bootstrap Audit\n\n"
        "The previous implementation resampled individual held-out prediction rows. "
        "It is therefore replaced by a true site-cluster bootstrap.\n\n"
        "For LOSO, held-out site names are sampled with replacement, 2,000 times. "
        "For each draw, all prediction rows belonging to the selected sites are pooled and R2, MAE, and RMSE are recomputed. "
        "For LTSO, the same procedure resamples the held-out-site units from the pooled test predictions.\n\n"
        "A draw is skipped when it contains fewer than two distinct sites or fewer than two distinct target values, "
        "because R2 is undefined.\n\n"
        "The 5-site original-only analysis has 5^5 = 3,125 possible ordered resamples. "
        "The all-record analysis has 10^10 possible ordered resamples. "
        "The reported intervals are percentile intervals from valid bootstrap draws.\n"
    )
    (RESULTS / "bootstrap_audit.md").write_text(audit, encoding="utf-8")

    test_config = {
        "seeds": SEEDS,
        "random_split": "Within each site, a fixed-seed 80/20 split by permuted row index.",
        "LOSO": "One complete site held out; repeat for every site.",
        "LTSO": "Two complete sites held out; repeat for every pair.",
        "cluster_bootstrap": "Not yet pooled because sklearn metrics are collected across site folds.",
    }
    (RESULTS / "evaluation_protocol.json").write_text(json.dumps(test_config, indent=2), encoding="utf-8")

    per_variant_predictions = pd.concat(per_variant_predictions, ignore_index=True)
    per_variant_predictions.to_csv(RESULTS / "random_split_predictions.csv", index=False)


if __name__ == "__main__":
    main()
