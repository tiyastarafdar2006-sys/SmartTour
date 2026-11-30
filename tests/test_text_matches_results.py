from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import r2_score


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-3


def _table(text: str, header: str) -> list[list[str]]:
    lines = text.splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 1:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not all(set(cell) <= {"-", ":"} for cell in cells):
            rows.append(cells)
    return rows


def _assert_close(actual: str, expected: float) -> None:
    assert abs(float(actual.replace(",", "")) - float(expected)) <= TOLERANCE


def test_reported_results_match_source_csvs():
    subprocess.run(
        [sys.executable, str(ROOT / "src" / "render_paper.py")],
        cwd=ROOT,
        check=True,
    )
    text = (ROOT / "CONFERENCE_PAPER_RENDERED.md").read_text(encoding="utf-8")
    assert not re.search(r"\{\{[^{}]+\}\}", text)

    random_source = pd.read_csv(ROOT / "results" / "random_split_metrics.csv")
    random_source = random_source[random_source["Variant"] == "original_only"].set_index("Model")
    random_labels = {
        "Global Mean Baseline": "Global Mean Baseline",
        "Site Mean Baseline": "Site Mean Baseline",
        "Simple Ridge (population + infrastructure)": "Two-feature Ridge",
        "Linear Regression": "Linear Regression",
        "Ridge Regression": "Ridge Regression",
        "Random Forest": "Random Forest",
        "Extra Trees": "Extra Trees",
        "Gradient Boosting": "Gradient Boosting",
    }
    random_rows = _table(
        text,
        "| Model / baseline | Mean R-squared | SD R-squared | Mean MAE (visitors/year) | Mean RMSE |",
    )
    assert {row[0] for row in random_rows} == set(random_labels.values())
    for model, label in random_labels.items():
        row = next(item for item in random_rows if item[0] == label)
        source = random_source.loc[model]
        for actual, column in zip(row[1:], ("R2_mean", "R2_SD", "MAE_mean", "RMSE_mean")):
            expected = float(f"{source[column]:.1f}") if column in {"MAE_mean", "RMSE_mean"} else float(f"{source[column]:.4f}")
            _assert_close(actual, expected)

    stp_source = pd.read_csv(ROOT / "results" / "stp_evaluation_metrics.csv").set_index("Model")
    stp_rows = _table(
        text,
        "| Model / baseline | Mean R-squared (SD) | Mean MAE (SD) | Mean RMSE (SD) |",
    )
    assert len(stp_rows) == len(stp_source)
    for row in stp_rows:
        source = stp_source.loc[row[0]]
        for cell, mean_column, sd_column in zip(
            row[1:],
            ("R2_mean", "MAE_mean", "RMSE_mean"),
            ("R2_SD", "MAE_SD", "RMSE_SD"),
        ):
            actual_mean, actual_sd = map(float, re.findall(r"-?\d+(?:\.\d+)?", cell))
            _assert_close(str(actual_mean), float(f"{source[mean_column]:.4f}"))
            _assert_close(str(actual_sd), float(f"{source[sd_column]:.4f}"))

    linear = stp_source.loc["Linear Regression"]
    stp_summary = re.search(
        r"Linear Regression mean R-squared ([\d.]+); SD ([\d.]+)", text
    )
    assert stp_summary
    _assert_close(stp_summary.group(1), linear["R2_mean"])
    _assert_close(stp_summary.group(2), linear["R2_SD"])
    stp_predictions = pd.read_csv(ROOT / "results" / "stp_actual_vs_predicted_seed0.csv")
    seed0_r2 = r2_score(stp_predictions["STP_Actual"], stp_predictions["STP_Predicted"])
    seed0_summary = re.search(r"its R-squared is ([\d.]+) for n=(\d+)", text)
    assert seed0_summary
    _assert_close(seed0_summary.group(1), seed0_r2)
    assert int(seed0_summary.group(2)) == len(stp_predictions)

    loso_source = pd.read_csv(ROOT / "results" / "loso_ci.csv")
    loso_source = loso_source[
        (loso_source["Variant"] == "original_only") & (loso_source["Mode"] == "LOSO")
    ].set_index("Model")
    fold_source = pd.read_csv(ROOT / "results" / "loso_folds_original_only.csv")
    fold_means = fold_source[fold_source["Mode"] == "LOSO"].groupby("Model")["R2"].mean()
    held_rows = _table(
        text,
        "| Model | Pooled R-squared | Bootstrap 95% CI | Per-fold mean R-squared |",
    )
    held_labels = {
        "Global Mean": "Global Mean Baseline",
        "Linear": "Linear Regression",
        "Ridge": "Ridge Regression",
        "Random Forest": "Random Forest",
        "Extra Trees": "Extra Trees",
        "Gradient Boosting": "Gradient Boosting",
    }
    assert [row[0] for row in held_rows] == list(held_labels)
    for row in held_rows:
        model = held_labels[row[0]]
        source = loso_source.loc[model]
        lower, upper = map(float, re.findall(r"-?\d+(?:\.\d+)?", row[2]))
        _assert_close(row[1], source["R2_mean"])
        _assert_close(str(lower), source["R2_CI_lower"])
        _assert_close(str(upper), source["R2_CI_upper"])
        _assert_close(row[3], fold_means.loc[model])

    rank_source = pd.read_csv(ROOT / "results" / "stp_rank_robustness.csv")
    rank_source = rank_source[
        (rank_source["Variant"] == "all_records") &
        rank_source["Concentration"].isin([20, 50])
    ].set_index(["Site", "Concentration"])
    rank_rows = _table(
        text,
        "| Site | Median rank (20) | 5th–95th percentile (20) | P(top-1) (20) | "
        "P(bottom-1) (20) | Median rank (50) | 5th–95th percentile (50) | "
        "P(top-1) (50) | P(bottom-1) (50) |",
    )
    assert len(rank_rows) == len(rank_source.index.get_level_values("Site").unique())
    for row in rank_rows:
        for concentration, start in ((20, 1), (50, 5)):
            source = rank_source.loc[(row[0], concentration)]
            values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", row[start + 1])]
            reported = [row[start], *[str(value) for value in values], row[start + 2], row[start + 3]]
            columns = [
                "Median_Rank", "P05_Rank", "P95_Rank",
                "Probability_Top1", "Probability_Bottom1",
            ]
            for actual, column in zip(reported, columns):
                _assert_close(actual, source[column])

    duplicate_source = pd.read_csv(ROOT / "results" / "duplicates_report.csv")
    duplicate_sentence = re.search(
        r"at 1e-3 the near-duplicate share was ([^\r\n]+)", text
    )
    assert duplicate_sentence
    duplicate_text = duplicate_sentence.group(1).rstrip(".")
    expected_sites = duplicate_source.set_index("Site")["near_duplicate_share_1e-3"]
    overall = duplicate_source["near_duplicate_records_1e-3"].sum() / duplicate_source["n_rows"].sum()
    if expected_sites.mul(100).round(2).eq(0).all() and round(overall * 100, 2) == 0:
        assert duplicate_text == f"{overall * 100:.2f}% at every site and overall"
    else:
        for site, share in expected_sites.items():
            if round(share * 100, 2) != 0:
                assert f"{site} {share * 100:.2f}%" in duplicate_text
        assert f"overall {overall * 100:.2f}%" in duplicate_text

    variance = pd.read_csv(ROOT / "results" / "variance_decomposition.csv")
    eta2 = variance.loc[
        variance["Variant"] == "original_only", "Between_site_variance_eta2"
    ].iloc[0]
    eta2_text = re.search(r"Between-site variance explains only ([\d.]+)", text)
    assert eta2_text
    _assert_close(eta2_text.group(1), eta2)

    correlations = pd.read_csv(ROOT / "results" / "stp_vs_footfall_corr.csv")
    all_records = correlations[correlations["Variant"] == "all_records"].iloc[0]
    rho_text = re.findall(
        r"rho (-?\d+(?:\.\d+)?), (?:bootstrap )?95% CI "
        r"(-?\d+(?:\.\d+)?)[\u2013-](-?\d+(?:\.\d+)?)",
        text,
    )
    assert len(rho_text) >= 2
    for rho, lower, upper in rho_text:
        _assert_close(rho, all_records["Spearman_rho"])
        _assert_close(lower, all_records["Spearman_rho_CI_lower"])
        _assert_close(upper, all_records["Spearman_rho_CI_upper"])

    ridge = random_source.loc["Ridge Regression"]
    narrative = re.search(
        r"Ridge regression has mean R-squared ([\d.]+) and mean MAE ([\d,]+\.\d+)",
        text,
    )
    assert narrative
    _assert_close(narrative.group(1), float(f"{ridge['R2_mean']:.4f}"))
    _assert_close(narrative.group(2), float(f"{ridge['MAE_mean']:.1f}"))

    abstract_loso = re.search(
        r"Leave-one-site-out evaluation gives pooled R-squared ([\d.-]+) "
        r"\(95% CI ([\d.-]+)-([\d.-]+)\), but site-level footfall variance "
        r"is only ([\d.]+)% of the total",
        text,
    )
    discussion_loso = re.search(
        r"Linear and Ridge regression reach pooled R-squared ([\d.-]+) and "
        r"([\d.-]+), respectively \(site-bootstrap 95% CIs "
        r"([\d.-]+)-([\d.-]+) and ([\d.-]+)-([\d.-]+)\), against "
        r"([\d.-]+) for the global mean; because only ([\d.]+)% of footfall "
        r"variance lies between sites",
        text,
    )
    assert abstract_loso and discussion_loso
    linear_loso = loso_source.loc["Linear Regression"]
    ridge_loso = loso_source.loc["Ridge Regression"]
    global_loso = loso_source.loc["Global Mean Baseline"]
    variance_pct = float(eta2 * 100)
    abstract_expected = (
        ridge_loso["R2_mean"],
        ridge_loso["R2_CI_lower"],
        ridge_loso["R2_CI_upper"],
        variance_pct,
    )
    for actual, expected, digits in zip(abstract_loso.groups(), abstract_expected, (3, 3, 3, 2)):
        _assert_close(actual, float(f"{expected:.{digits}f}"))
    discussion_expected = (
        linear_loso["R2_mean"],
        ridge_loso["R2_mean"],
        linear_loso["R2_CI_lower"],
        linear_loso["R2_CI_upper"],
        ridge_loso["R2_CI_lower"],
        ridge_loso["R2_CI_upper"],
        global_loso["R2_mean"],
        variance_pct,
    )
    for actual, expected, digits in zip(discussion_loso.groups(), discussion_expected, (3, 3, 3, 3, 3, 3, 3, 2)):
        _assert_close(actual, float(f"{expected:.{digits}f}"))

    rank_story = re.search(
        r"Lodh is last in ([\d.]+)% \(concentration 20\) to ([\d.]+)% "
        r"\(concentration 50\).*?Panchghagh is first in ([\d.]+)% to "
        r"([\d.]+)%.*?Dassam is a competitor for first place "
        r"\(([\d.]+)% and ([\d.]+)%\)",
        text,
    )
    assert rank_story
    all_rank_source = rank_source
    expected_probabilities = (
        all_rank_source.loc[("Lodh Waterfall", 20), "Probability_Bottom1"],
        all_rank_source.loc[("Lodh Waterfall", 50), "Probability_Bottom1"],
        all_rank_source.loc[("Panchghagh Falls", 20), "Probability_Top1"],
        all_rank_source.loc[("Panchghagh Falls", 50), "Probability_Top1"],
        all_rank_source.loc[("Dassam Falls", 20), "Probability_Top1"],
        all_rank_source.loc[("Dassam Falls", 50), "Probability_Top1"],
    )
    for actual, expected in zip(rank_story.groups(), expected_probabilities):
        _assert_close(actual, float(f"{expected * 100:.0f}"))

    assert "Table 4 gives all-record site-rank sensitivity" in text
    assert (
        "The held-site (leave-one-site-out) test is weakly informative here, "
        "because the five source-file sites differ little in footfall."
    ) in text

    kmeans_scores = pd.read_csv(ROOT / "results" / "kmeans_selection_current.csv")
    selected_k = kmeans_scores.loc[kmeans_scores["Silhouette_Score"].idxmax()]
    kmeans_summary = pd.read_csv(
        ROOT / "results" / "kmeans_cluster_summary_current.csv"
    ).set_index("Cluster")
    kmeans_provenance = pd.read_csv(
        ROOT / "results" / "kmeans_cluster_provenance_current.csv"
    ).set_index("Cluster")
    kmeans_text = re.search(
        r"Among K=2 through K=6, K=(\d+) had the highest silhouette score "
        r"\(([\d.]+)\)\. The selected solution assigns ([\d,]+) records "
        r"\(([\d.]+)%\) to Cluster 0 and ([\d,]+) \(([\d.]+)%\) to Cluster 1\.",
        text,
    )
    assert kmeans_text
    expected_kmeans = (
        str(int(selected_k["K"])),
        f"{selected_k['Silhouette_Score']:.4f}",
        f"{int(kmeans_summary.loc[0, 'Records']):,}",
        f"{kmeans_summary.loc[0, 'Share'] * 100:.2f}",
        f"{int(kmeans_summary.loc[1, 'Records']):,}",
        f"{kmeans_summary.loc[1, 'Share'] * 100:.2f}",
    )
    assert kmeans_text.groups() == expected_kmeans
    for cluster in (0, 1):
        source_counts = kmeans_provenance.loc[cluster]
        expected = (
            f"Cluster {cluster} contains {int(source_counts['original']):,} source-file, "
            f"{int(source_counts['model_augmented']):,} model-augmented, and "
            f"{int(source_counts['documented_external']):,} documented-external records"
        )
        assert expected in text
    assert "figures/kmeans_selection_current.png" in text
