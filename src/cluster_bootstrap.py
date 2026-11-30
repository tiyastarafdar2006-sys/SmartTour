from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VARIANTS = ["original_only", "original_plus_documented_external", "all_records"]
MODES = ["loso", "ltso"]


def metrics(part):
    y_true = part["y_true"].to_numpy(dtype=float)
    y_pred = part["y_pred"].to_numpy(dtype=float)
    if len(np.unique(y_true)) < 2:
        return None
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def array_metrics(y_true, y_pred):
    if len(np.unique(y_true)) < 2:
        return None
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
    }


def bootstrap(predictions):
    rows = []
    audit_skipped = {}
    for (variant, model), part in predictions.groupby(["Variant", "Model"], sort=True):
        sites = part["Name"].drop_duplicates().to_numpy()
        site_arrays = {
            site: (
                part.loc[part["Name"] == site, "y_true"].to_numpy(dtype=float),
                part.loc[part["Name"] == site, "y_pred"].to_numpy(dtype=float),
            )
            for site in sites
        }
        rng = np.random.default_rng(42)
        boot = []
        skipped = 0
        for _ in range(2000):
            chosen = rng.choice(sites, size=len(sites), replace=True)
            distinct = np.unique(chosen)
            if len(distinct) < 2:
                skipped += 1
                continue
            y_true = np.concatenate([site_arrays[site][0] for site in chosen])
            y_pred = np.concatenate([site_arrays[site][1] for site in chosen])
            value = array_metrics(y_true, y_pred)
            if value is None:
                skipped += 1
                continue
            boot.append(value)
        values = pd.DataFrame(boot)
        pooled = metrics(part)
        if pooled is None:
            continue
        row = {
            "Variant": variant,
            "Model": model,
            "R2_mean": pooled["R2"],
            "MAE_mean": pooled["MAE"],
            "RMSE_mean": pooled["RMSE"],
            "R2_CI_lower": float(values["R2"].quantile(0.025)),
            "R2_CI_upper": float(values["R2"].quantile(0.975)),
            "MAE_CI_lower": float(values["MAE"].quantile(0.025)),
            "MAE_CI_upper": float(values["MAE"].quantile(0.975)),
            "RMSE_CI_lower": float(values["RMSE"].quantile(0.025)),
            "RMSE_CI_upper": float(values["RMSE"].quantile(0.975)),
            "Bootstrap_resamples": 2000,
            "Bootstrap_valid": len(values),
            "Bootstrap_skipped": skipped,
        }
        rows.append(row)
        audit_skipped[(variant, model)] = skipped
    return pd.DataFrame(rows), audit_skipped


def main():
    for mode in MODES:
        parts = []
        for variant in VARIANTS:
            path = RESULTS / f"{mode}_predictions_{variant}.csv"
            if path.exists():
                frame = pd.read_csv(path)
                frame["Variant"] = variant
                parts.append(frame)
        if not parts:
            continue
        predictions = pd.concat(parts, ignore_index=True)
        table, skipped = bootstrap(predictions)
        table.insert(1, "Mode", "LTSO" if mode == "ltso" else "LOSO")
        table.to_csv(RESULTS / f"{mode}_ci.csv", index=False)

    audit = (
        "# Cluster Bootstrap Audit\n\n"
        "Resampling unit: held-out destination site names.\n\n"
        "For each model and provenance variant, 2,000 draws sample site names with replacement "
        "and pool all predictions belonging to the selected sites. R2, MAE, and RMSE are recomputed "
        "for each valid draw. Draws with fewer than two distinct sites or fewer than two distinct "
        "target values are skipped because R2 is undefined.\n\n"
        "For LOSO original-only, n=5 held-out site units gives 5^5=3,125 possible ordered draws. "
        "For LOSO all-record, n=10 gives 10^10 possible ordered draws. "
        "For LTSO original-only, the held-out units are pairs drawn from five sites (10 unique pairs).\n"
        "Percentile confidence intervals use the 2.5th and 97.5th percentiles of valid draws.\n"
    )
    (RESULTS / "bootstrap_audit.md").write_text(audit, encoding="utf-8")


if __name__ == "__main__":
    main()
