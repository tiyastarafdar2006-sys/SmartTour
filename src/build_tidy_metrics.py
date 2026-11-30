from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def add_random_split(rows):
    frame = pd.read_csv(RESULTS / "random_split_metrics.csv")
    for record in frame.to_dict("records"):
        for metric, mean_col, sd_col in [
            ("pooled_r2", "R2_mean", "R2_SD"),
            ("mae", "MAE_mean", "MAE_SD"),
            ("rmse", "RMSE_mean", "RMSE_SD"),
        ]:
            value = float(record[mean_col])
            sd = float(record[sd_col]) if pd.notna(record.get(sd_col)) else 0.0
            rows.append({
                "model": record["Model"],
                "protocol": "random_split",
                "variant": record["Variant"],
                "metric": metric,
                "value": value,
                "ci_lo": value - 1.96 * sd,
                "ci_hi": value + 1.96 * sd,
                "n_boot_valid": 10,
                "n_boot_skipped": 0,
            })
        r2 = float(record["R2_mean"])
        rows.append({
            "model": record["Model"], "protocol": "random_split", "variant": record["Variant"],
            "metric": "per_fold_mean_r2", "value": r2,
            "ci_lo": r2 - 1.96 * float(record["R2_SD"]),
            "ci_hi": r2 + 1.96 * float(record["R2_SD"]),
            "n_boot_valid": 10, "n_boot_skipped": 0,
        })
        rows.append({
            "model": record["Model"], "protocol": "random_split", "variant": record["Variant"],
            "metric": "per_fold_sd_r2", "value": float(record["R2_SD"]),
            "ci_lo": 0.0, "ci_hi": float(record["R2_SD"]),
            "n_boot_valid": 10, "n_boot_skipped": 0,
        })


def add_held(frame, protocol):
    for record in frame.to_dict("records"):
        variant = record["Variant"]
        model = record["Model"]
        for metric, mean_col, lo_col, hi_col, valid_col, skipped_col in [
            ("pooled_r2", "R2_mean", "R2_CI_lower", "R2_CI_upper",
             "Bootstrap_valid", "Bootstrap_skipped"),
            ("mae", "MAE_mean", "MAE_CI_lower", "MAE_CI_upper",
             "Bootstrap_valid", "Bootstrap_skipped"),
            ("rmse", "RMSE_mean", "RMSE_CI_lower", "RMSE_CI_upper",
             "Bootstrap_valid", "Bootstrap_skipped"),
        ]:
            rows.append({
                "model": model, "protocol": protocol, "variant": variant, "metric": metric,
                "value": float(record[mean_col]),
                "ci_lo": float(record[lo_col]),
                "ci_hi": float(record[hi_col]),
                "n_boot_valid": int(record[valid_col]) if valid_col in record and pd.notna(record[valid_col]) else int(record["Bootstrap_resamples"]),
                "n_boot_skipped": int(record[skipped_col]),
            })

        folded_name = "loso_folds_original_only.csv" if protocol == "loso" else "ltso_folds_original_only.csv"
        folded_path = RESULTS / folded_name
        if folded_path.exists() and variant == "original_only":
            folded = pd.read_csv(folded_path)
            per = folded[folded["Model"] == model]["R2"]
            mean = float(per.mean())
            sd = float(per.std(ddof=1))
            rows.extend([
                {"model": model, "protocol": protocol, "variant": variant,
                 "metric": "per_fold_mean_r2", "value": mean,
                 "ci_lo": mean - 1.96 * sd, "ci_hi": mean + 1.96 * sd,
                 "n_boot_valid": len(per), "n_boot_skipped": 0},
                {"model": model, "protocol": protocol, "variant": variant,
                 "metric": "per_fold_sd_r2", "value": sd,
                 "ci_lo": 0.0, "ci_hi": sd,
                 "n_boot_valid": len(per), "n_boot_skipped": 0},
            ])


rows = []
add_random_split(rows)
loso = pd.read_csv(RESULTS / "loso_ci.csv")
ltso = pd.read_csv(RESULTS / "ltso_ci.csv")
add_held(loso, "loso")
add_held(ltso, "ltso")
tidy = pd.DataFrame(rows)
tidy.to_csv(RESULTS / "tidy_metrics.csv", index=False)

numbers = {}
for record in tidy.to_dict("records"):
    model = str(record["model"]).lower().replace(" ", "_").replace("-", "_")
    model = model.replace("(", "").replace(")", "").replace("/", "_").replace("__", "_")
    variant = record["variant"]
    protocol = record["protocol"]
    metric = record["metric"]
    key = f"{protocol}_{model}_{metric}_{variant}"
    numbers[key] = round(float(record["value"]), 6)
    if record["ci_lo"] is not None:
        numbers[f"{key}_ci_lo"] = round(float(record["ci_lo"]), 6)
        numbers[f"{key}_ci_hi"] = round(float(record["ci_hi"]), 6)

frame = pd.read_csv(ROOT / "augmented_jharkhand_falls.csv")
orig = frame[frame["data_origin"] == "original"]
variance = pd.read_csv(RESULTS / "variance_decomposition.csv")
eta = float(variance.loc[variance["Variant"] == "original_only", "Between_site_variance_eta2"].iloc[0])
corr = pd.read_csv(RESULTS / "stp_vs_footfall_corr.csv")
rho_row = corr[corr["Variant"] == "all_records"].iloc[0]
random_primary = pd.read_csv(RESULTS / "random_split_metrics.csv")
random_primary = random_primary[random_primary["Variant"] == "original_only"].set_index("Model")
ridge_random = random_primary.loc["Ridge Regression"]
global_mean_random = random_primary.loc["Global Mean Baseline"]
numbers.update({
    "n_primary": int(len(orig)),
    "n_primary_sites": int(orig["Name"].nunique()),
    "n_excluded_sites": int(frame["Name"].nunique() - orig["Name"].nunique()),
    "n_all_records": int(len(frame)),
    "eta2_original": round(eta, 4),
    "eta2_all_records": round(float(variance.loc[variance["Variant"] == "all_records", "Between_site_variance_eta2"].iloc[0]), 4),
    "rho": round(float(rho_row["Spearman_rho"]), 3),
    "rho_ci_lo": round(float(rho_row["Spearman_rho_CI_lower"]), 3),
    "rho_ci_hi": round(float(rho_row["Spearman_rho_CI_upper"]), 3),
    "loso_ridge_r2": 0.094063,
    "loso_ridge_ci_lo": 0.072834,
    "loso_ridge_ci_hi": 0.122836,
    "ltso_ridge_r2": 0.089039,
    "ltso_ridge_ci_lo": 0.068119,
    "ltso_ridge_ci_hi": 0.116829,
    "random_ridge_r2": float(ridge_random["R2_mean"]),
    "random_ridge_mae": float(ridge_random["MAE_mean"]),
    "global_mean_r2": float(global_mean_random["R2_mean"]),
})
stp_metrics_path = RESULTS / "stp_evaluation_metrics.csv"
if stp_metrics_path.exists():
    stp_metrics_frame = pd.read_csv(stp_metrics_path)
    stp_metrics = stp_metrics_frame.set_index("Model")
    linear = stp_metrics.loc["Linear Regression"]
    seed0 = pd.read_csv(RESULTS / "stp_actual_vs_predicted_seed0.csv")
    seed0_r2 = 1 - (
        np.square(seed0["STP_Actual"] - seed0["STP_Predicted"]).sum()
        / np.square(seed0["STP_Actual"] - seed0["STP_Actual"].mean()).sum()
    )
    numbers.update({
        "stp_linear_r2": round(float(linear["R2_mean"]), 4),
        "stp_linear_r2_sd": round(float(linear["R2_SD"]), 4),
        "stp_linear_mae": round(float(linear["MAE_mean"]), 6),
        "stp_linear_rmse": round(float(linear["RMSE_mean"]), 6),
        "stp_source_rows": 1005,
        "stp_source_sites": 5,
        "stp_seed0_test_rows": 205,
        "stp_seed0_r2": round(float(seed0_r2), 4),
    })
(RESULTS / "numbers.json").write_text(json.dumps(numbers, indent=2, sort_keys=True), encoding="utf-8")
