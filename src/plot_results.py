from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "savefig.dpi": 300})


def demand_variants():
    frame = pd.read_csv(RESULTS / "random_split_metrics.csv")
    frame = frame[frame["Variant"] == "original_only"]
    names = ["Global Mean Baseline", "Site Mean Baseline", "Simple Ridge (population + infrastructure)",
             "Linear Regression", "Random Forest", "Extra Trees", "Gradient Boosting"]
    frame = frame.set_index("Model").loc[names].reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = range(len(frame))
    ax.bar(x, frame["R2_mean"], yerr=frame["R2_SD"], capsize=3, color="#527a9e")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(list(x), [name.replace(" (population + infrastructure)", "") for name in names], rotation=25, ha="right")
    ax.set_ylabel("R-squared")
    ax.set_title("Random split - original-only records")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_random_split_original_only.png", bbox_inches="tight")
    plt.close(fig)


def site_heldout():
    frame = pd.read_csv(RESULTS / "loso_metrics.csv")
    frame = frame[frame["Variant"] == "original_only"]
    frame = frame.sort_values("R2_mean")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = range(len(frame))
    ax.barh(list(y), frame["R2_mean"], color="#b36a5e")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(list(y), frame["Model"])
    ax.set_xlabel("Pooled R-squared")
    ax.set_title("Leave-one-site-out - original-only records")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_loso_original_only.png", bbox_inches="tight")
    plt.close(fig)


def main():
    demand_variants()
    site_heldout()

    corr = pd.read_csv(RESULTS / "stp_vs_footfall_corr.csv")
    corr.to_csv(FIGURES.parent / "results" / "stp_vs_footfall_corr.csv", index=False)


if __name__ == "__main__":
    main()
