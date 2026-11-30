from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_main():
    frames = []
    for name, mode in [
        ("random_split_metrics.csv", "Random split"),
        ("loso_metrics.csv", "LOSO"),
        ("lotso_metrics.csv", "LTSO"),
    ]:
        frame = pd.read_csv(RESULTS / name)
        if "R2_mean" not in frame:
            continue
        frame["Mode"] = mode
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    keep = [column for column in [
        "Variant", "Mode", "Model", "R2_mean", "R2_CI_lower", "R2_CI_upper",
        "MAE_mean", "MAE_CI_lower", "MAE_CI_upper",
        "RMSE_mean", "RMSE_CI_lower", "RMSE_CI_upper",
    ] if column in combined.columns]
    return combined[keep]


def main():
    random = pd.read_csv(RESULTS / "random_split_metrics.csv")
    loso = pd.read_csv(RESULTS / "loso_metrics.csv")
    lotso = pd.read_csv(RESULTS / "lotso_metrics.csv")

    primary = pd.concat([
        random[random["Variant"] == "original_only"].assign(Mode="Random split"),
        loso[loso["Variant"] == "original_only"].assign(Mode="LOSO"),
        lotso[lotso["Variant"] == "original_only"].assign(Mode="LTSO"),
    ], ignore_index=True)
    primary.to_csv(RESULTS / "demand_by_variant.csv", index=False)
    primary.to_csv(RESULTS / "main_table.csv", index=False)

    markdown = primary.to_markdown(index=False)
    (RESULTS / "main_table.md").write_text(markdown, encoding="utf-8")
    latex = primary.to_latex(index=False, escape=False, float_format="%.4f")
    (RESULTS / "main_table.tex").write_text(latex, encoding="utf-8")

    hyperparams = pd.DataFrame([
        {"Model": "Global Mean Baseline", "Parameters": "Training-fold mean", "Selection": "Deterministic"},
        {"Model": "Simple Ridge", "Parameters": "Population_Density, Infrastructure_Score; alpha=1.0", "Selection": "Preset honest baseline"},
        {"Model": "Linear Regression", "Parameters": "StandardScaler; ordinary least squares", "Selection": "Deterministic"},
        {"Model": "Ridge Regression", "Parameters": "StandardScaler; alpha=1.0", "Selection": "Preset, no test-fold tuning"},
        {"Model": "Random Forest", "Parameters": "300 trees; min_samples_leaf=2", "Selection": "Fixed seed and preset"},
        {"Model": "Extra Trees", "Parameters": "300 trees; min_samples_leaf=2", "Selection": "Fixed seed and preset"},
        {"Model": "Gradient Boosting", "Parameters": "200 estimators", "Selection": "Fixed seed and preset"},
    ])
    hyperparams.to_csv(RESULTS / "hyperparameters.csv", index=False)

    kmeans = pd.DataFrame([
        {"Variant": "all_variants", "Mode": "Random split/LOSO/LTSO",
         "Ablation": "Plain vs K-Means",
         "R2": None, "MAE": None, "RMSE": None,
         "Status": "Pending nested-training implementation"}
    ])
    kmeans.to_csv(RESULTS / "kmeans_ablation.csv", index=False)


if __name__ == "__main__":
    main()
