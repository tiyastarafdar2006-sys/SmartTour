import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
template = ROOT / "CONFERENCE_PAPER_PLAN_AND_DRAFT.md"
numbers_path = ROOT / "results" / "numbers.json"
output = ROOT / "CONFERENCE_PAPER_RENDERED.md"


def render_paper():
    numbers = json.loads(numbers_path.read_text(encoding="utf-8"))
    text = template.read_text(encoding="utf-8")

    model_order = [
        "Global Mean Baseline",
        "Site Mean Baseline",
        "Simple Ridge (population + infrastructure)",
        "Linear Regression",
        "Ridge Regression",
        "Random Forest",
        "Extra Trees",
        "Gradient Boosting",
    ]
    model_labels = {
        "Simple Ridge (population + infrastructure)": "Two-feature Ridge",
    }

    random = pd.read_csv(ROOT / "results" / "random_split_metrics.csv")
    random = random[(random["Variant"] == "original_only") & random["Model"].isin(model_order)]
    random = random.set_index("Model").loc[model_order].reset_index()
    random_rows = [
        "| Model / baseline | Mean R-squared | SD R-squared | Mean MAE (visitors/year) | Mean RMSE |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in random.to_dict("records"):
        name = model_labels.get(row["Model"], row["Model"])
        random_rows.append(
            f"| {name} | {row['R2_mean']:.4f} | {row['R2_SD']:.4f} | "
            f"{row['MAE_mean']:,.1f} | {row['RMSE_mean']:,.1f} |"
        )
    text = text.replace("{{RANDOM_SPLIT_TABLE}}", "\n".join(random_rows))

    stp_eval = pd.read_csv(ROOT / "results" / "stp_evaluation_metrics.csv")
    stp_order = [
        "Global Mean Baseline", "Site Mean Baseline", "Linear Regression",
        "Ridge Regression", "Random Forest", "Extra Trees", "Gradient Boosting",
    ]
    stp_eval = stp_eval.set_index("Model").loc[stp_order].reset_index()
    stp_rows = [
        "| Model / baseline | Mean R-squared (SD) | Mean MAE (SD) | Mean RMSE (SD) |",
        "|---|---:|---:|---:|",
    ]
    for row in stp_eval.to_dict("records"):
        stp_rows.append(
            f"| {row['Model']} | {row['R2_mean']:.4f} ({row['R2_SD']:.4f}) | "
            f"{row['MAE_mean']:.4f} ({row['MAE_SD']:.4f}) | "
            f"{row['RMSE_mean']:.4f} ({row['RMSE_SD']:.4f}) |"
        )
    text = text.replace("{{STP_EVALUATION_TABLE}}", "\n".join(stp_rows))

    loso = pd.read_csv(ROOT / "results" / "loso_ci.csv")
    loso = loso[(loso["Variant"] == "original_only") & (loso["Mode"] == "LOSO")]
    folds = pd.read_csv(ROOT / "results" / "loso_folds_original_only.csv")
    folds = folds[folds["Mode"] == "LOSO"].groupby("Model")["R2"].mean()
    held_site_order = [
        ("Global Mean Baseline", "Global Mean"),
        ("Linear Regression", "Linear"),
        ("Ridge Regression", "Ridge"),
        ("Random Forest", "Random Forest"),
        ("Extra Trees", "Extra Trees"),
        ("Gradient Boosting", "Gradient Boosting"),
    ]
    loso = loso.set_index("Model")
    held_site_rows = [
        "| Model | Pooled R-squared | Bootstrap 95% CI | Per-fold mean R-squared |",
        "|---|---:|---:|---:|",
    ]
    for model, label in held_site_order:
        row = loso.loc[model]
        held_site_rows.append(
            f"| {label} | {row['R2_mean']:.4f} | "
            f"[{row['R2_CI_lower']:.4f}, {row['R2_CI_upper']:.4f}] | "
            f"{folds.loc[model]:.4f} |"
        )
    text = text.replace("{{HELD_SITE_TABLE}}", "\n".join(held_site_rows))

    rank = pd.read_csv(ROOT / "results" / "stp_rank_robustness.csv")
    rank = rank[(rank["Variant"] == "all_records") & rank["Concentration"].isin([20, 50])]
    rank = rank.sort_values(["Site", "Concentration"]).set_index(["Site", "Concentration"])
    rank_rows = [
        "| Site | Median rank (20) | 5th–95th percentile (20) | P(top-1) (20) | "
        "P(bottom-1) (20) | Median rank (50) | 5th–95th percentile (50) | "
        "P(top-1) (50) | P(bottom-1) (50) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sites = rank.index.get_level_values("Site").unique()
    for site in sites:
        row20 = rank.loc[(site, 20)]
        row50 = rank.loc[(site, 50)]
        rank_rows.append(
            f"| {site} | {row20['Median_Rank']:.4f} | "
            f"{row20['P05_Rank']:.4f}–{row20['P95_Rank']:.4f} | "
            f"{row20['Probability_Top1']:.4f} | {row20['Probability_Bottom1']:.4f} | "
            f"{row50['Median_Rank']:.4f} | "
            f"{row50['P05_Rank']:.4f}–{row50['P95_Rank']:.4f} | "
            f"{row50['Probability_Top1']:.4f} | {row50['Probability_Bottom1']:.4f} |"
        )
    text = text.replace("{{STP_RANK_TABLE}}", "\n".join(rank_rows))

    duplicates = pd.read_csv(ROOT / "results" / "duplicates_report.csv")
    site_shares = duplicates.set_index("Site")["near_duplicate_share_1e-3"] * 100
    overall_share = duplicates["near_duplicate_records_1e-3"].sum() / duplicates["n_rows"].sum()
    if site_shares.round(2).eq(0).all() and round(overall_share * 100, 2) == 0:
        duplicate_share_sentence = f"{overall_share * 100:.2f}% at every site and overall"
    else:
        site_share_text = "; ".join(
            f"{site} {share:.2f}%"
            for site, share in site_shares.items()
            if round(share, 2) != 0
        )
        if site_share_text:
            duplicate_share_sentence = (
                f"{site_share_text}; overall {overall_share * 100:.2f}%"
            )
        else:
            duplicate_share_sentence = f"overall {overall_share * 100:.2f}%"
    text = text.replace("{{DUPLICATE_SHARE_SENTENCE}}", duplicate_share_sentence)

    variance = pd.read_csv(ROOT / "results" / "variance_decomposition.csv")
    eta2 = variance.loc[variance["Variant"] == "original_only", "Between_site_variance_eta2"].iloc[0]
    numbers["eta2"] = float(eta2)

    loso_results = loso
    linear_loso = loso_results.loc["Linear Regression"]
    ridge_loso = loso_results.loc["Ridge Regression"]
    global_loso = loso_results.loc["Global Mean Baseline"]
    rank_results = rank
    rank_results = rank_results.reset_index().set_index(["Site", "Concentration"])
    kmeans_scores = pd.read_csv(ROOT / "results" / "kmeans_selection_current.csv")
    kmeans_summary = pd.read_csv(ROOT / "results" / "kmeans_cluster_summary_current.csv").set_index("Cluster")
    kmeans_provenance = pd.read_csv(ROOT / "results" / "kmeans_cluster_provenance_current.csv").set_index("Cluster")
    selected_k_row = kmeans_scores.loc[kmeans_scores["Silhouette_Score"].idxmax()]
    cluster0 = kmeans_summary.loc[0]
    cluster1 = kmeans_summary.loc[1]
    cluster0_origins = kmeans_provenance.loc[0]
    cluster1_origins = kmeans_provenance.loc[1]
    csv_values = {
        "loso_linear_r2_3": f"{linear_loso['R2_mean']:.3f}",
        "loso_ridge_r2_3": f"{ridge_loso['R2_mean']:.3f}",
        "loso_linear_ci_lo_3": f"{linear_loso['R2_CI_lower']:.3f}",
        "loso_linear_ci_hi_3": f"{linear_loso['R2_CI_upper']:.3f}",
        "loso_ridge_ci_lo_3": f"{ridge_loso['R2_CI_lower']:.3f}",
        "loso_ridge_ci_hi_3": f"{ridge_loso['R2_CI_upper']:.3f}",
        "loso_global_r2_3": f"{global_loso['R2_mean']:.3f}",
        "between_site_variance_pct": f"{eta2 * 100:.2f}",
        "lodh_bottom_20_pct": f"{rank_results.loc[('Lodh Waterfall', 20), 'Probability_Bottom1'] * 100:.0f}",
        "lodh_bottom_50_pct": f"{rank_results.loc[('Lodh Waterfall', 50), 'Probability_Bottom1'] * 100:.0f}",
        "panchghagh_top_20_pct": f"{rank_results.loc[('Panchghagh Falls', 20), 'Probability_Top1'] * 100:.0f}",
        "panchghagh_top_50_pct": f"{rank_results.loc[('Panchghagh Falls', 50), 'Probability_Top1'] * 100:.0f}",
        "dassam_top_20_pct": f"{rank_results.loc[('Dassam Falls', 20), 'Probability_Top1'] * 100:.0f}",
        "dassam_top_50_pct": f"{rank_results.loc[('Dassam Falls', 50), 'Probability_Top1'] * 100:.0f}",
        "kmeans_k": f"{int(selected_k_row['K'])}",
        "kmeans_silhouette": f"{selected_k_row['Silhouette_Score']:.4f}",
        "kmeans_cluster0_n": f"{int(cluster0['Records']):,}",
        "kmeans_cluster0_pct": f"{cluster0['Share'] * 100:.2f}",
        "kmeans_cluster1_n": f"{int(cluster1['Records']):,}",
        "kmeans_cluster1_pct": f"{cluster1['Share'] * 100:.2f}",
        "cluster0_sourcefile": f"{int(cluster0_origins['original']):,}",
        "cluster0_augmented": f"{int(cluster0_origins['model_augmented']):,}",
        "cluster0_external": f"{int(cluster0_origins['documented_external']):,}",
        "cluster1_sourcefile": f"{int(cluster1_origins['original']):,}",
        "cluster1_augmented": f"{int(cluster1_origins['model_augmented']):,}",
        "cluster1_external": f"{int(cluster1_origins['documented_external']):,}",
    }

    missing = sorted(
        set(re.findall(r"\{\{([^{}]+)\}\}", text)) - set(numbers) - set(csv_values)
    )
    if missing:
        raise SystemExit("Missing numbers.json keys: " + ", ".join(missing))

    def render(match):
        key = match.group(1)
        if key in csv_values:
            return csv_values[key]
        value = numbers[key]
        if isinstance(value, float) and key.endswith("_mae"):
            return f"{value:,.1f}"
        if isinstance(value, int) and abs(value) >= 1000:
            return f"{value:,}"
        if isinstance(value, float):
            if abs(value) >= 100:
                return f"{value:,.1f}"
            return f"{value:.4f}"
        return str(value)

    text = re.sub(r"\{\{([^{}]+)\}\}", render, text)
    output.write_text(text, encoding="utf-8")
    return output


if __name__ == "__main__":
    render_paper()
