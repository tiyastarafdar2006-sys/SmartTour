from pathlib import Path
import csv
import re
import matplotlib.image as mpimg
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_tidy_and_numbers_exist():
    assert (ROOT / "results" / "tidy_metrics.csv").exists()
    assert (ROOT / "results" / "numbers.json").exists()


def test_rendered_template_no_placeholders():
    source = ROOT / "CONFERENCE_PAPER_PLAN_AND_DRAFT.md"
    import subprocess
    subprocess.run(["python", "src/render_paper.py"], cwd=ROOT, check=True)
    rendered = (ROOT / "CONFERENCE_PAPER_RENDERED.md").read_text(encoding="utf-8")
    assert not re.search(r"\{\{[^{}]+\}\}", rendered)
    headings = [
        "## 1. Introduction",
        "### 1.1 General",
        "### 1.2 Literature review",
        "### 1.3 Research gap",
        "### 1.4 Contribution",
        "## 2. Proposed Method",
        "### 2.1 General Framework",
        "### 2.2 Algorithm",
        "### 2.3 Flow Diagram",
        "### 2.4 Steps",
        "## 3. Result Section",
        "## 4. Conclusion and Future Scope",
        "## References",
    ]
    positions = [rendered.index(heading) for heading in headings]
    assert positions == sorted(positions)


def test_figure4_panel_a_title(monkeypatch):
    import runpy
    from matplotlib.axes import Axes

    titles = []
    set_title = Axes.set_title

    def capture_title(axis, label, *args, **kwargs):
        titles.append(label)
        return set_title(axis, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", capture_title)
    plots = runpy.run_path(str(ROOT / "src" / "plots.py"))
    plots["figure2"]()
    assert "(a) Source-file random split" in titles
    assert (ROOT / "figures" / "fig_random_split_original_only.png").exists()


def test_submission_tables_cover_every_evaluated_model():
    import subprocess
    subprocess.run(["python", "src/render_paper.py"], cwd=ROOT, check=True)
    rendered = (ROOT / "CONFERENCE_PAPER_RENDERED.md").read_text(encoding="utf-8")
    for model in [
        "Global Mean Baseline", "Site Mean Baseline", "Two-feature Ridge",
        "Linear Regression", "Ridge Regression", "Random Forest",
        "Extra Trees", "Gradient Boosting",
    ]:
        assert model in rendered
    assert "leave-one-site-out" in rendered.lower()
    assert "leave-two-sites-out" not in rendered.lower()
    assert "Bootstrap 95% CI" in rendered
    assert "P(bottom-1) (50)" in rendered
    assert "within each site into 80% training and 20% evaluation partitions" in rendered.lower()


def test_stp_analysis_outputs_and_formula_reconstruction_caveat():
    results = ROOT / "results"
    figures = ROOT / "figures"
    matrix = pd.read_csv(
        results / "stp_sourcefile_correlation_matrix.csv", index_col=0
    )
    np.testing.assert_allclose(matrix.to_numpy(), matrix.to_numpy().T, atol=1e-10)
    np.testing.assert_allclose(np.diag(matrix), np.ones(len(matrix)), atol=1e-10)

    metrics = pd.read_csv(results / "stp_evaluation_metrics.csv").set_index("Model")
    assert metrics.loc["Linear Regression", "R2_mean"] > 0.98
    predictions = pd.read_csv(results / "stp_actual_vs_predicted_seed0.csv")
    assert len(predictions) == 205
    assert predictions[["STP_Actual", "STP_Predicted"]].notna().all().all()
    assert (figures / "fig_sourcefile_correlation_matrix.png").exists()
    assert (figures / "fig_stp_actual_vs_predicted_sourcefile.png").exists()

    rendered = (ROOT / "CONFERENCE_PAPER_RENDERED.md").read_text(encoding="utf-8").lower()
    assert "not a forecast of independently observed sustainability" in rendered
    assert "annual crowd density in the crowdsensing component" in rendered


def test_deleting_tidy_row_is_detectable():
    tidy = pd.read_csv(ROOT / "results" / "tidy_metrics.csv")
    loso = pd.read_csv(ROOT / "results" / "loso_ci.csv")
    ridges = tidy[
        (tidy["model"] == "Ridge Regression") &
        (tidy["protocol"] == "loso") &
        (tidy["variant"] == "original_only") &
        (tidy["metric"] == "pooled_r2")
    ]
    source = loso[
        (loso["Model"] == "Ridge Regression") &
        (loso["Variant"] == "original_only") &
        (loso["Mode"] == "LOSO")
    ]
    assert len(ridges) == len(source) == 1
    assert abs(float(ridges.iloc[0]["value"]) - float(source.iloc[0]["R2_mean"])) < 1e-3


def test_figure3_points_match_tidy():
    tidy = pd.read_csv(ROOT / "results" / "tidy_metrics.csv")
    loso = pd.read_csv(ROOT / "results" / "loso_ci.csv")
    ltso = pd.read_csv(ROOT / "results" / "ltso_ci.csv")
    for csv_frame, protocol in [(loso, "loso"), (ltso, "ltso")]:
        for record in csv_frame[csv_frame["Variant"] == "original_only"].to_dict("records"):
            row = tidy[
                (tidy["model"] == record["Model"]) &
                (tidy["protocol"] == protocol) &
                (tidy["variant"] == "original_only") &
                (tidy["metric"] == "pooled_r2")
            ]
            assert len(row) == 1
            assert abs(float(row.iloc[0]["value"]) - float(record["R2_mean"])) < 1e-6
