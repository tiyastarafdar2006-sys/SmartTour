from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    rows = []
    for mode, folded_name in [
        ("LOSO", "loso"),
        ("LTSO", "lotso"),
    ]:
        for variant in [
            "original_only",
            "original_plus_documented_external",
            "all_records",
        ]:
            folded = pd.read_csv(RESULTS / f"{folded_name}_folds_{variant}.csv")
            pooled = pd.read_csv(RESULTS / f"{folded_name}_metrics.csv")
            pooled = pooled[pooled["Variant"] == variant]
            for model in folded["Model"].drop_duplicates():
                per_fold = folded[folded["Model"] == model]
                pooled_row = pooled[pooled["Model"] == model]
                rows.append({
                    "Variant": variant,
                    "Mode": mode,
                    "Model": model,
                    "Per_fold_mean_R2": float(per_fold["R2"].mean()),
                    "Per_fold_SD_R2": float(per_fold["R2"].std()),
                    "Pooled_R2": float(pooled_row.iloc[0]["R2_mean"]) if not pooled_row.empty else None,
                })

    pd.DataFrame(rows).to_csv(RESULTS / "metric_data_matrix.csv", index=False)

    loso_per_site = pd.read_csv(RESULTS / "loso_folds_original_only.csv")
    loso_per_site.to_csv(RESULTS / "loso_per_site.csv", index=False)


if __name__ == "__main__":
    main()
