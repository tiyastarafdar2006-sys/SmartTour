from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "augmented_jharkhand_falls.csv"
RESULTS = ROOT / "results"

FEATURES = [
    "Elevation",
    "Slope",
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Population_Density",
    "Attraction_Score",
    "Distance_to_Nearest_attraction",
    "Road_Proximity",
    "Infrastructure_Score",
    "Social_Media_Activity",
    "Sentiment_Score",
]


def exact_duplicates(frame: pd.DataFrame) -> int:
    return int(frame.duplicated(subset=["Name", *FEATURES], keep=False).sum())


def near_duplicate_count(frame: pd.DataFrame, tolerance: float = 1e-6) -> int:
    numeric = frame[FEATURES].to_numpy(dtype=float)
    sites = frame["Name"].to_numpy()
    count = 0
    for site in np.unique(sites):
        values = numeric[sites == site]
        if len(values) < 2:
            continue
        for i in range(len(values)):
            distances = np.max(np.abs(values[i + 1 :] - values[i]), axis=1)
            count += int(np.sum(distances <= tolerance))
    return count


def main() -> None:
    frame = pd.read_csv(DATA)
    if "data_origin" not in frame.columns:
        raise ValueError("Required provenance column data_origin is missing")
    if set(frame["data_origin"].dropna().unique()) - {"original", "model_augmented", "documented_external"}:
        raise ValueError("Unknown provenance class found")

    RESULTS.mkdir(parents=True, exist_ok=True)

    counts = (
        frame.groupby(["Name", "data_origin"])
        .size()
        .rename("count")
        .reset_index()
    )
    pivot = counts.pivot(index="Name", columns="data_origin", values="count").fillna(0).astype(int)
    for column in ["original", "model_augmented", "documented_external"]:
        if column not in pivot:
            pivot[column] = 0
    pivot["total"] = pivot.sum(axis=1)
    pivot["original_percent"] = 100.0 * pivot["original"] / pivot["total"]
    pivot["model_augmented_percent"] = 100.0 * pivot["model_augmented"] / pivot["total"]
    pivot["documented_external_percent"] = 100.0 * pivot["documented_external"] / pivot["total"]
    pivot = pivot[
        ["total", "original", "model_augmented", "documented_external",
         "original_percent", "model_augmented_percent", "documented_external_percent"]
    ].reset_index()
    pivot.to_csv(RESULTS / "provenance_by_site.csv", index=False)

    duplicate_count = exact_duplicates(frame)
    near_count = near_duplicate_count(frame)
    too_few = pivot[pivot["original"] == 0][["Name", "original", "total"]]

    (RESULTS / "duplicates_report.txt").write_text(
        "Near-duplicate definition: exact or maximum absolute feature difference <= 1e-6 "
        "within the same site.\n"
        f"Exact/duplicate-feature rows (counted with keep=False): {duplicate_count}\n"
        f"Near-duplicate pairs: {near_count}\n",
        encoding="utf-8",
    )

    pivot.to_csv(ROOT / "data" / "processed" / "provenance_by_site.csv", index=False) if (ROOT / "data" / "processed").exists() else None

    with (ROOT / "BLOCKERS.md").open("w", encoding="utf-8") as stream:
        stream.write("# Reproducibility Blockers\n\n")
        stream.write("## Current blockers\n\n")
        stream.write("1. The annual `Crowd_Density(yearly)` target is a proxy; independent ticket or gate-count data are unavailable.\n")
        stream.write("2. STP weights are a reference-model formula and have not been justified by an expert survey.\n")
        stream.write("3. There are only ten destination sites, so site-held-out estimates have low power and large uncertainty.\n")
        stream.write("4. Independent STP ground truth is unavailable.\n\n")
        stream.write("## Sites with no original records\n\n")
        if too_few.empty:
            stream.write("None.\n")
        else:
            stream.write(too_few.to_csv(index=False))
            stream.write("\n")

    variants = {
        "original_only": frame[frame["data_origin"] == "original"].copy(),
        "original_plus_documented_external": frame[
            frame["data_origin"].isin(["original", "documented_external"])
        ].copy(),
        "all_records": frame.copy(),
    }
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "processed").mkdir(exist_ok=True)
    for name, subset in variants.items():
        subset.to_csv(ROOT / "data" / "processed" / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
