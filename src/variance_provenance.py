from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "augmented_jharkhand_falls.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TARGET = "Crowd_Density(yearly)"


def variance_decomposition(frame, label):
    groups = [part[TARGET].to_numpy(dtype=float) for _, part in frame.groupby("Name")]
    overall = frame[TARGET].to_numpy(dtype=float)
    grand = overall.mean()
    between = sum(len(group) * (group.mean() - grand) ** 2 for group in groups)
    within = sum(((group - group.mean()) ** 2).sum() for group in groups)
    total = between + within
    eta_squared = between / total if total else np.nan

    if len(groups) > 1:
        f_stat, p_value = stats.f_oneway(*groups)
    else:
        f_stat, p_value = np.nan, np.nan
    return {
        "Variant": label,
        "n_sites": frame["Name"].nunique(),
        "n_records": len(frame),
        "Between_site_variance_eta2": float(eta_squared),
        "Within_site_variance_share": float(within / total) if total else np.nan,
        "F_statistic": float(f_stat),
        "ANOVA_p": float(p_value),
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)

    decomposed = [
        variance_decomposition(frame[frame["data_origin"] == "original"], "original_only"),
        variance_decomposition(frame[frame["data_origin"] == "model_augmented"], "model_augmented_only"),
        variance_decomposition(frame[frame["data_origin"] == "documented_external"], "documented_external_only"),
        variance_decomposition(frame, "all_records"),
    ]
    original_plus_external = frame[
        frame["data_origin"].isin(["original", "documented_external"])
    ]
    decomposed.append(
        variance_decomposition(original_plus_external, "original_plus_documented_external")
    )
    pd.DataFrame(decomposed).to_csv(RESULTS / "variance_decomposition.csv", index=False)

    footfall = (
        frame.groupby(["Name", "data_origin"])[TARGET]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    footfall.columns = ["Name", "data_origin", "Mean_Footfall", "SD_Footfall", "Record_Count"]
    footfall.to_csv(RESULTS / "footfall_by_site_provenance.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5.5))
        origins = ["original", "model_augmented", "documented_external"]
        colors = {"original": "#4c78a8", "model_augmented": "#f58518", "documented_external": "#54a24b"}
        for origin in origins:
            part = frame[frame["data_origin"] == origin]
            ax.violinplot([part.loc[part["Name"] == site, TARGET].to_numpy()
                           for site in sorted(part["Name"].unique())],
                          positions=range(len(sorted(part["Name"].unique()))),
                          widths=0.7, showmeans=True)
        ax.set_title("Footfall distribution by site and provenance")
        ax.set_xlabel("Site")
        ax.set_ylabel("Annual footfall proxy")
        ax.set_xticks(range(len(sorted(frame["Name"].unique()))),
                      sorted(frame["Name"].unique()), rotation=35, ha="right")
        fig.tight_layout()
        fig.savefig(FIGURES / "footfall_by_site.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        (RESULTS / "footfall_plot_error.txt").write_text(str(exc), encoding="utf-8")


if __name__ == "__main__":
    main()
