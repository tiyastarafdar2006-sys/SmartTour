from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "augmented_jharkhand_falls.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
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
K_VALUES = range(2, 7)
RANDOM_STATE = 42


def main() -> None:
    frame = pd.read_csv(DATA_PATH)
    if frame[FEATURES].isna().any().any():
        raise ValueError("K-Means features contain missing values")
    scaled = StandardScaler().fit_transform(frame[FEATURES])

    scores = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(scaled)
        scores.append(
            {
                "K": k,
                "Silhouette_Score": silhouette_score(scaled, labels),
                "Inertia": model.inertia_,
            }
        )
    score_frame = pd.DataFrame(scores)
    best_k = int(
        score_frame.loc[score_frame["Silhouette_Score"].idxmax(), "K"]
    )
    score_frame.to_csv(RESULTS / "kmeans_selection_current.csv", index=False)

    model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    clustered = frame[["Name", "data_origin"]].copy()
    clustered["Cluster"] = model.fit_predict(scaled)
    cluster_summary = (
        clustered.groupby("Cluster", sort=True)
        .size()
        .rename("Records")
        .reset_index()
    )
    cluster_summary["Share"] = cluster_summary["Records"] / len(clustered)
    cluster_summary.to_csv(RESULTS / "kmeans_cluster_summary_current.csv", index=False)

    provenance = pd.crosstab(
        clustered["Cluster"], clustered["data_origin"]
    ).reindex(columns=["original", "model_augmented", "documented_external"], fill_value=0)
    provenance.to_csv(RESULTS / "kmeans_cluster_provenance_current.csv")
    sites = pd.crosstab(clustered["Cluster"], clustered["Name"])
    sites.to_csv(RESULTS / "kmeans_cluster_sites_current.csv")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, left = plt.subplots(figsize=(8.5, 4.4))
    right = left.twinx()
    left.plot(
        score_frame["K"],
        score_frame["Silhouette_Score"],
        color="#286caa",
        marker="o",
        linewidth=2,
        label="Silhouette score",
    )
    right.plot(
        score_frame["K"],
        score_frame["Inertia"],
        color="#d4562c",
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Inertia",
    )
    left.axvline(best_k, color="#a8372b", linestyle=":", linewidth=1.5)
    left.set_xticks(list(K_VALUES))
    left.set_xlabel("Number of clusters (K)")
    left.set_ylabel("Silhouette score", color="#286caa")
    right.set_ylabel("Within-cluster sum of squares", color="#d4562c")
    left.set_title("Exploratory K-Means selection on standardized indicator records")
    left.grid(axis="y", alpha=0.25)
    handles_left, labels_left = left.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    left.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="best",
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(
        FIGURES / "kmeans_selection_current.png",
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print(
        f"Analyzed {len(frame)} records; selected K={best_k} "
        f"(silhouette={score_frame.loc[score_frame['K'] == best_k, 'Silhouette_Score'].iloc[0]:.4f})."
    )


if __name__ == "__main__":
    main()
