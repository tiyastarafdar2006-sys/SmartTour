from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_stp.stp import STPComputer  # noqa: E402


DATA = ROOT / "data" / "processed" / "original_only.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FEATURES = [
    "Elevation", "Slope", "Temperature", "Humidity", "Wind Speed",
    "Population_Density", "Attraction_Score", "Distance_to_Nearest_attraction",
    "Road_Proximity", "Infrastructure_Score", "Social_Media_Activity",
    "Sentiment_Score", "Crowd_Density(yearly)",
]
CORRELATION_FEATURES = [*FEATURES, "STP"]
SEEDS = range(10)


def split_within_site(frame: pd.DataFrame, seed: int):
    rng = np.random.default_rng(seed)
    train_parts = []
    test_parts = []
    for site in sorted(frame["Name"].unique()):
        site_frame = frame[frame["Name"] == site]
        order = rng.permutation(len(site_frame))
        cutoff = int(0.8 * len(site_frame))
        train_parts.append(site_frame.iloc[order[:cutoff]])
        test_parts.append(site_frame.iloc[order[cutoff:]])
    return pd.concat(train_parts).copy(), pd.concat(test_parts).copy()


def score(y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def make_models(seed: int):
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=seed
        ),
    }


def write_correlation_matrix(frame: pd.DataFrame):
    fitted = STPComputer().fit(frame)
    stp_values, _ = fitted.compute_stp(frame)
    numeric = frame[FEATURES].copy()
    numeric["STP"] = stp_values
    correlation = numeric[CORRELATION_FEATURES].corr(method="pearson")
    correlation.to_csv(RESULTS / "stp_sourcefile_correlation_matrix.csv")

    labels = [
        "Elevation", "Slope", "Temp.", "Humidity", "Wind",
        "Population", "Attraction", "Distance", "Road", "Infrastructure",
        "Social media", "Sentiment", "Annual crowd", "STP",
    ]
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=55, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_title("Source-file feature correlation (Pearson r)")
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = correlation.iloc[row, col]
            if pd.notna(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(image, ax=ax, shrink=0.78, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_sourcefile_correlation_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return correlation


def run_evaluation(frame: pd.DataFrame):
    records = []
    seed0_plot = None
    for seed in SEEDS:
        train, test = split_within_site(frame, seed)
        stp = STPComputer().fit(train)
        y_train, _ = stp.compute_stp(train)
        y_test, _ = stp.compute_stp(test)

        scaler = StandardScaler()
        x_train = scaler.fit_transform(train[FEATURES])
        x_test = scaler.transform(test[FEATURES])

        predictions = {
            "Global Mean Baseline": np.full(len(test), float(np.mean(y_train))),
            "Site Mean Baseline": test["Name"].map(
                pd.Series(y_train, index=train["Name"].to_numpy()).groupby(level=0).mean()
            ).to_numpy(),
        }
        for name, model in make_models(seed).items():
            model.fit(x_train, y_train)
            predictions[name] = model.predict(x_test)
        for name, y_pred in predictions.items():
            records.append({"Seed": seed, "Model": name, **score(y_test, y_pred)})

        if seed == 0:
            seed0_plot = pd.DataFrame({
                "Name": test["Name"].to_numpy(),
                "data_origin": test["data_origin"].to_numpy(),
                "STP_Actual": y_test,
                "STP_Predicted": predictions["Linear Regression"],
            })

    metrics = pd.DataFrame(records).groupby("Model", sort=False).agg(
        R2_mean=("R2", "mean"),
        R2_SD=("R2", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_SD=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_SD=("RMSE", "std"),
    ).reset_index()
    metrics.to_csv(RESULTS / "stp_evaluation_metrics.csv", index=False)
    seed0_plot.to_csv(RESULTS / "stp_actual_vs_predicted_seed0.csv", index=False)

    seed0_r2 = float(
        pd.DataFrame(records).query("Seed == 0 and Model == 'Linear Regression'")["R2"].iloc[0]
    )
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    ax.scatter(
        seed0_plot["STP_Actual"], seed0_plot["STP_Predicted"],
        alpha=0.68, s=24, color="#3578a8", edgecolors="white", linewidths=0.35,
    )
    low = float(min(seed0_plot["STP_Actual"].min(), seed0_plot["STP_Predicted"].min()))
    high = float(max(seed0_plot["STP_Actual"].max(), seed0_plot["STP_Predicted"].max()))
    ax.plot([low, high], [low, high], linestyle="--", color="#ba3d35", label="Ideal match")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Formula-derived STP (actual)")
    ax.set_ylabel("Linear-regression STP (predicted)")
    ax.set_title("Source-file STP formula reconstruction (seed 0)")
    ax.text(
        0.04, 0.96, f"R-squared = {seed0_r2:.4f}; n = {len(seed0_plot)}",
        transform=ax.transAxes, va="top",
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_stp_actual_vs_predicted_sourcefile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    write_correlation_matrix(frame)
    run_evaluation(frame)


if __name__ == "__main__":
    main()
