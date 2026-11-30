from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "savefig.dpi": 300})


def figure2():
    frame = pd.read_csv(RESULTS / "random_split_metrics.csv")
    frame = frame[frame["Variant"] == "original_only"]
    names = ["Global Mean Baseline", "Site Mean Baseline", "Simple Ridge (population + infrastructure)",
             "Linear Regression", "Ridge Regression", "Random Forest", "Extra Trees", "Gradient Boosting"]
    frame = frame.set_index("Model").loc[names].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(len(names))
    axes[0].bar(x, frame["R2_mean"], yerr=frame["R2_SD"], capsize=3)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, [name.replace(" (population + infrastructure)", "") for name in names],
                       rotation=30, ha="right")
    axes[0].set_ylabel("R-squared")
    axes[0].set_title("(a) Source-file random split")

    axes[1].bar(x, frame["MAE_mean"], yerr=frame["MAE_SD"], capsize=3)
    axes[1].set_xticks(x, [name.replace(" (population + infrastructure)", "") for name in names],
                       rotation=30, ha="right")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("(b) Prediction error")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_random_split_original_only.png", bbox_inches="tight")
    plt.close(fig)


def figure3():
    loso = pd.read_csv(RESULTS / "loso_ci.csv")
    ltso = pd.read_csv(RESULTS / "ltso_ci.csv")
    model_order = ["Simple Ridge (population + infrastructure)", "Ridge Regression",
                   "Random Forest", "Linear Regression", "Gradient Boosting",
                   "Global Mean Baseline", "Extra Trees"]
    loso = loso[(loso["Variant"] == "original_only") & loso["Model"].isin(model_order)].copy()
    ltso = ltso[(ltso["Variant"] == "original_only") & ltso["Model"].isin(model_order)].copy()
    loso = loso.set_index("Model").loc[model_order].reset_index()
    ltso = ltso.set_index("Model").loc[model_order].reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(model_order))
    ax.errorbar(loso["R2_mean"], y + 0.18,
                xerr=np.vstack([loso["R2_mean"] - loso["R2_CI_lower"],
                                loso["R2_CI_upper"] - loso["R2_mean"]]),
                fmt="o", capsize=3, label="LOSO")
    ax.errorbar(ltso["R2_mean"], y - 0.18,
                xerr=np.vstack([ltso["R2_mean"] - ltso["R2_CI_lower"],
                                ltso["R2_CI_upper"] - ltso["R2_mean"]]),
                fmt="o", capsize=3, label="LTSO")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, model_order)
    ax.set_xlabel("Pooled R-squared")
    ax.set_title("Original-only held-site evaluation")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_held_site_original_only.png", bbox_inches="tight")
    plt.close(fig)


def figure4():
    corr = pd.read_csv(RESULTS / "stp_vs_footfall_corr.csv")
    all_row = corr[corr["Variant"] == "all_records"].iloc[0]
    frame = pd.read_csv(RESULTS / "footfall_by_site_provenance.csv")
    stp = pd.read_csv(RESULTS / "stp_rank_robustness.csv")
    stp = stp[(stp["Variant"] == "all_records") & (stp["Concentration"] == 50)] if "Concentration" in stp else stp
    foot = pd.read_csv(ROOT / "paper_outputs" / "tables" / "T13_stp_vs_demand_correlation.csv")

    colors = {"original": "#4c78a8", "model_augmented": "#f58518", "documented_external": "#54a24b"}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for origin in colors:
        part = foot[foot["Data Origin"] == origin]
        ax.scatter(part["Annual Footfall"] / 1000, part["Mean STP"],
                   label=origin.replace("_", " "), color=colors[origin])
    ax.set_xlabel("Annual footfall proxy (thousand visitors/year)")
    ax.set_ylabel("Mean STP")
    ax.set_title("All-record sensitivity: STP vs footfall")
    ax.text(0.02, 0.02,
            f"Spearman rho={all_row['Spearman_rho']:.3f}; 95% CI "
            f"[{all_row['Spearman_rho_CI_lower']:.3f}, {all_row['Spearman_rho_CI_upper']:.3f}]",
            transform=ax.transAxes)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_stp_vs_footfall.png", bbox_inches="tight")
    plt.close(fig)


def main():
    old = [
        FIGURES / "conference_random_split_performance.png",
        FIGURES / "conference_spatial_transfer.png",
        FIGURES / "conference_stp_vs_footfall.png",
    ]
    for path in old:
        if path.exists():
            path.unlink()
    figure2()
    figure3()
    figure4()


if __name__ == "__main__":
    main()
