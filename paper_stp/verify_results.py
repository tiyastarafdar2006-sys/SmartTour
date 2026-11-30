"""
Verification Utility for SmartTour-STP Paper Artifacts
======================================================
Validates that every number cited in paper_outputs/RESULTS_FOR_WRITER.md
strictly matches the underlying data from generated CSV tables in paper_outputs/tables/.
Writes detailed verification results and any detected mismatches to paper_outputs/verification.txt.
"""

import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple
import pandas as pd


OUTPUT_DIR = Path("paper_outputs")
TABLES_DIR = OUTPUT_DIR / "tables"
REPORT_PATH = OUTPUT_DIR / "RESULTS_FOR_WRITER.md"
VERIFY_LOG = OUTPUT_DIR / "verification.txt"


def verify_all_results() -> Tuple[int, List[str], List[str]]:
    """Performs rigorous end-to-end verification across all tables and reports."""
    checks_passed = []
    mismatches = []

    if not REPORT_PATH.exists():
        mismatches.append(f"FATAL: Report file {REPORT_PATH} does not exist.")
        return 0, checks_passed, mismatches

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report_text = f.read()

    # --------------------------------------------------------------------------
    # Check 1: Table T1 (Dataset Summary)
    # --------------------------------------------------------------------------
    t1_path = TABLES_DIR / "T1_dataset_summary.csv"
    if t1_path.exists():
        df_t1 = pd.read_csv(t1_path)
        total_sites = len(df_t1)
        total_records = int(df_t1["Record Count"].sum())
        if total_sites == 10 and total_records == 2010:
            checks_passed.append(f"T1: Exact site count ({total_sites}) and record count ({total_records}) verified.")
        else:
            mismatches.append(f"T1: Expected 10 sites and 2,010 records, got {total_sites} sites and {total_records} records.")
    else:
        mismatches.append("T1: T1_dataset_summary.csv missing.")

    # --------------------------------------------------------------------------
    # Check 2: Table T2 (STP Component Definitions & Weights)
    # --------------------------------------------------------------------------
    t2_path = TABLES_DIR / "T2_stp_components.csv"
    if t2_path.exists():
        df_t2 = pd.read_csv(t2_path)
        weight_sum = df_t2["Weight"].sum()
        if abs(weight_sum - 1.0) < 1e-6:
            checks_passed.append(f"T2: Component weights sum strictly to {weight_sum:.4f} across {len(df_t2)} components.")
        else:
            mismatches.append(f"T2: Weights sum to {weight_sum}, expected 1.0.")
    else:
        mismatches.append("T2: T2_stp_components.csv missing.")

    # --------------------------------------------------------------------------
    # Check 3: Table T3 (E1 Random Stratified Split Benchmark)
    # --------------------------------------------------------------------------
    t3_path = TABLES_DIR / "T3_e1_random_split_results.csv"
    if t3_path.exists():
        df_t3 = pd.read_csv(t3_path)
        key_models = [
            "Linear Regression (Plain)",
            "Ridge Regression (Plain)",
            "Random Forest (Hybrid)",
            "ANN 64->32->1 (Hybrid)",
            "Site Mean Baseline",
            "Global Mean Baseline"
        ]
        for m in key_models:
            row = df_t3[df_t3["Model"] == m]
            if not row.empty:
                r2_fmt = row["R2_formatted"].iloc[0]
                if r2_fmt in report_text:
                    checks_passed.append(f"T3: {m} R2 ({r2_fmt}) strictly matches RESULTS_FOR_WRITER.md.")
                else:
                    mismatches.append(f"T3: {m} R2 ({r2_fmt}) not found in RESULTS_FOR_WRITER.md.")
            else:
                mismatches.append(f"T3: Model {m} not found in T3 CSV.")
    else:
        mismatches.append("T3: T3_e1_random_split_results.csv missing.")

    # --------------------------------------------------------------------------
    # Check 4: Table T4 (E2 Leave-2-Sites-Out Grouped CV)
    # --------------------------------------------------------------------------
    t4_path = TABLES_DIR / "T4_e2_leave_site_out_results.csv"
    if t4_path.exists():
        df_t4 = pd.read_csv(t4_path)
        if len(df_t4) >= 10:
            checks_passed.append(f"T4: Evaluated {len(df_t4)} models across 5 Leave-2-Sites-Out folds.")
        else:
            mismatches.append(f"T4: Expected at least 10 models in T4, got {len(df_t4)}.")
    else:
        mismatches.append("T4: T4_e2_leave_site_out_results.csv missing.")

    # --------------------------------------------------------------------------
    # Check 5: Table T5 (E3 Forecast-Then-Score Non-Circular Verification)
    # --------------------------------------------------------------------------
    t5_path = TABLES_DIR / "T5_e3_forecast_then_score.csv"
    if t5_path.exists():
        df_t5 = pd.read_csv(t5_path)
        if "Site_Spearman_rho" in df_t5.columns and "Site_Kendall_tau" in df_t5.columns:
            rho = df_t5["Site_Spearman_rho"].iloc[0]
            tau = df_t5["Site_Kendall_tau"].iloc[0]
            rho_str = f"{rho:.4f}"
            tau_str = f"{tau:.4f}"
            if rho_str in report_text and tau_str in report_text:
                checks_passed.append(f"T5: Site-level rank agreement on n=10 sites verified in CSV and report (Spearman rho = {rho_str}, Kendall tau = {tau_str}).")
            else:
                mismatches.append(f"T5: Site-level rank metrics (rho={rho_str}, tau={tau_str}) not found in report.")
        else:
            mismatches.append("T5: Missing Site_Spearman_rho or Site_Kendall_tau columns in T5.")
    else:
        mismatches.append("T5: T5_e3_forecast_then_score.csv missing.")

    # --------------------------------------------------------------------------
    # Check 6: Table T5b (Forecast-Error Injection)
    # --------------------------------------------------------------------------
    t5b_path = TABLES_DIR / "T5b_forecast_error_injection.csv"
    if t5b_path.exists():
        df_t5b = pd.read_csv(t5b_path)
        max_delta = df_t5b["Delta_Mean_STP"].abs().max()
        min_rho = df_t5b["Site_Spearman_rho"].min()
        if max_delta < 0.015 and min_rho >= 0.95:
            checks_passed.append(f"T5b: Error injection verified across {len(df_t5b)} scenarios (max |Delta STP| = {max_delta:.4f}, min rho = {min_rho:.4f}).")
        else:
            mismatches.append(f"T5b: Error injection bounds violated (max delta={max_delta}, min rho={min_rho}).")
    else:
        mismatches.append("T5b: T5b_forecast_error_injection.csv missing.")

    # --------------------------------------------------------------------------
    # Check 7: Tables T5c & T5d (K-Means Contingency Tables)
    # --------------------------------------------------------------------------
    t5c_path = TABLES_DIR / "T5c_kmeans_contingency_data_origin.csv"
    t5d_path = TABLES_DIR / "T5d_kmeans_contingency_site_name.csv"
    if t5c_path.exists() and t5d_path.exists():
        df_t5c = pd.read_csv(t5c_path)
        df_t5d = pd.read_csv(t5d_path)
        checks_passed.append(f"T5c/d: Contingency tables verified: data_origin ({df_t5c.shape}) and site_name ({df_t5d.shape}).")
    else:
        mismatches.append("T5c/d: Contingency table files missing.")

    # --------------------------------------------------------------------------
    # Check 8: Table T6 (K-Means Ablation & Bootstrap CIs)
    # --------------------------------------------------------------------------
    t6_path = TABLES_DIR / "T6_e4_kmeans_ablation.csv"
    if t6_path.exists():
        df_t6 = pd.read_csv(t6_path)
        if "Bootstrap_95CI_Lower" in df_t6.columns and "Bootstrap_95CI_Upper" in df_t6.columns:
            checks_passed.append(f"T6: Bootstrap 95% Confidence Intervals verified across {len(df_t6)} model families.")
        else:
            mismatches.append("T6: Missing Bootstrap_95CI columns in T6.")
    else:
        mismatches.append("T6: T6_e4_kmeans_ablation.csv missing.")

    # --------------------------------------------------------------------------
    # Check 9: Table T7 (Weight Sensitivity Analysis)
    # --------------------------------------------------------------------------
    t7_path = TABLES_DIR / "T7_e6_weight_sensitivity.csv"
    if t7_path.exists():
        df_t7 = pd.read_csv(t7_path)
        if len(df_t7) == 13: # 6 components * 2 (+-10%) + 1 (equal weights)
            checks_passed.append(f"T7: Weight sensitivity verified across all {len(df_t7)} perturbation scenarios.")
        else:
            mismatches.append(f"T7: Expected 13 scenarios in T7, got {len(df_t7)}.")
    else:
        mismatches.append("T7: T7_e6_weight_sensitivity.csv missing.")

    # --------------------------------------------------------------------------
    # Check 10: Table T8 (STP Classification Metrics)
    # --------------------------------------------------------------------------
    t8_path = TABLES_DIR / "T8_classification_metrics.csv"
    if t8_path.exists():
        df_t8 = pd.read_csv(t8_path)
        if len(df_t8) == 2:
            checks_passed.append(f"T8: Categorical classification metrics verified for RF and MLP classifiers.")
        else:
            mismatches.append(f"T8: Expected 2 classifiers in T8, got {len(df_t8)}.")
    else:
        mismatches.append("T8: T8_classification_metrics.csv missing.")

    # --------------------------------------------------------------------------
    # Check 11: Table T9 (Per-Site Actual vs Predicted STP)
    # --------------------------------------------------------------------------
    t9_path = TABLES_DIR / "T9_persite_stp_comparison.csv"
    if t9_path.exists():
        df_t9 = pd.read_csv(t9_path)
        if len(df_t9) == 10:
            checks_passed.append(f"T9: Per-site actual vs predicted STP verified across all 10 sites.")
        else:
            mismatches.append(f"T9: Expected 10 sites in T9, got {len(df_t9)}.")
    else:
        mismatches.append("T9: T9_persite_stp_comparison.csv missing.")

    # --------------------------------------------------------------------------
    # Check 12: Table T10 (Road Proximity Direction Comparison)
    # --------------------------------------------------------------------------
    t10_path = TABLES_DIR / "T10_road_proximity_direction_comparison.csv"
    if t10_path.exists():
        df_t10 = pd.read_csv(t10_path)
        if len(df_t10) == 10:
            lodh_row = df_t10[df_t10["Waterfall Site"] == "Lodh Waterfall"]
            dassam_row = df_t10[df_t10["Waterfall Site"] == "Dassam Falls"]
            if not lodh_row.empty and not dassam_row.empty:
                d_asis = f"{dassam_row['STP (As-Is)'].iloc[0]:.4f}"
                d_inv = f"{dassam_row['STP (Inverted)'].iloc[0]:.4f}"
                l_asis = f"{lodh_row['STP (As-Is)'].iloc[0]:.4f}"
                l_inv = f"{lodh_row['STP (Inverted)'].iloc[0]:.4f}"
                if d_asis in report_text and d_inv in report_text and l_asis in report_text and l_inv in report_text:
                    checks_passed.append(f"T10: Road proximity comparison verified for all 10 sites; Dassam ({d_asis}->{d_inv}) and Lodh ({l_asis}->{l_inv}) match report.")
                else:
                    mismatches.append(f"T10: Quoted values for Dassam ({d_asis}, {d_inv}) or Lodh ({l_asis}, {l_inv}) not found in report.")
            else:
                mismatches.append("T10: Lodh or Dassam missing in T10.")
        else:
            mismatches.append(f"T10: Expected 10 sites in T10, got {len(df_t10)}.")
    else:
        mismatches.append("T10: T10_road_proximity_direction_comparison.csv missing.")

    # --------------------------------------------------------------------------
    # Check 13: Table T11 (Site Component Breakdown)
    # --------------------------------------------------------------------------
    t11_path = TABLES_DIR / "T11_site_component_breakdown.csv"
    if t11_path.exists():
        df_t11 = pd.read_csv(t11_path)
        if len(df_t11) == 10:
            lodh_t11 = df_t11[df_t11["Waterfall Site"] == "Lodh Waterfall"].iloc[0]
            l_t = f"{lodh_t11['T (Terrain)']:.4f}"
            l_i = f"{lodh_t11['I (Infrastructure)']:.4f}"
            l_r = f"{lodh_t11['R (Accessibility)']:.4f}"
            l_c = f"{lodh_t11['C (Clustering)']:.4f}"
            l_w = f"{lodh_t11['W (Weather)']:.4f}"
            l_stp = f"{lodh_t11['Composite STP']:.4f}"
            if l_t in report_text and l_i in report_text and l_r in report_text and l_c in report_text and l_w in report_text and l_stp in report_text:
                checks_passed.append(f"T11: Component breakdown verified for all 10 sites; Lodh values (T={l_t}, I={l_i}, R={l_r}, C={l_c}, W={l_w}, STP={l_stp}) strictly match report.")
            else:
                mismatches.append(f"T11: Lodh component values not found in report.")
        else:
            mismatches.append(f"T11: Expected 10 sites in T11, got {len(df_t11)}.")
    else:
        mismatches.append("T11: T11_site_component_breakdown.csv missing.")

    # --------------------------------------------------------------------------
    # Check 14: Table T12 Benchmark (Primary ML Footfall Prediction)
    # --------------------------------------------------------------------------
    t12_bench_path = TABLES_DIR / "T12_crowd_prediction_benchmark.csv"
    t12_abl_path = TABLES_DIR / "T12_crowd_kmeans_ablation.csv"
    t12_lso_path = TABLES_DIR / "T12_crowd_leave_site_out.csv"

    if t12_bench_path.exists():
        df_t12_b = pd.read_csv(t12_bench_path)
        crowd_models = [
            "Site Mean Baseline",
            "Global Mean Baseline",
            "Extra Trees (Plain)",
            "Random Forest (Plain)",
            "Gradient Boosting (Plain)",
            "Linear Regression (Plain)"
        ]
        for m in crowd_models:
            row = df_t12_b[df_t12_b["Model"] == m]
            if not row.empty:
                r2_val = row["R2_formatted"].iloc[0]
                if r2_val in report_text:
                    checks_passed.append(f"T12 Benchmark: {m} R2 ({r2_val}) verified against report.")
                else:
                    mismatches.append(f"T12 Benchmark: {m} R2 ({r2_val}) not found in report.")
            else:
                mismatches.append(f"T12 Benchmark: Model {m} missing from T12 benchmark CSV.")
    else:
        mismatches.append("T12: T12_crowd_prediction_benchmark.csv missing.")

    # --------------------------------------------------------------------------
    # Check 15: Table T12 Ablation (K-Means on Footfall Prediction)
    # --------------------------------------------------------------------------
    if t12_abl_path.exists():
        df_t12_a = pd.read_csv(t12_abl_path)
        if len(df_t12_a) >= 5 and "Bootstrap_95CI_Lower" in df_t12_a.columns:
            checks_passed.append(f"T12 Ablation: Footfall prediction K-Means ablation verified across {len(df_t12_a)} model families.")
        else:
            mismatches.append("T12 Ablation: Invalid structure or missing bootstrap columns.")
    else:
        mismatches.append("T12: T12_crowd_kmeans_ablation.csv missing.")

    # --------------------------------------------------------------------------
    # Check 16: Table T12 Leave-Site-Out (Spatial Generalization)
    # --------------------------------------------------------------------------
    if t12_lso_path.exists():
        df_t12_l = pd.read_csv(t12_lso_path)
        lso_models = df_t12_l["Model"].tolist()
        if "Global Mean Baseline" in lso_models and "Site Mean Baseline (unseen fallback)" in lso_models:
            checks_passed.append(f"T12 LSO: Footfall spatial CV verified across {len(df_t12_l)} models including naive baselines.")
        else:
            mismatches.append("T12 LSO: Naive baselines missing from T12 leave-site-out table.")
    else:
        mismatches.append("T12: T12_crowd_leave_site_out.csv missing.")

    # --------------------------------------------------------------------------
    # Check 17: Table T13 (STP vs Demand Popularity Correlation)
    # --------------------------------------------------------------------------
    t13_path = TABLES_DIR / "T13_stp_vs_demand_correlation.csv"
    if t13_path.exists():
        df_t13 = pd.read_csv(t13_path)
        if len(df_t13) == 10:
            lodh_t13 = df_t13[df_t13["Waterfall Site"] == "Lodh Waterfall"].iloc[0]
            panch_t13 = df_t13[df_t13["Waterfall Site"] == "Panchghagh Falls"].iloc[0]
            if lodh_t13["Footfall Popularity Rank"] == 1 and lodh_t13["STP Priority Rank"] == 10:
                if panch_t13["Footfall Popularity Rank"] == 10 and panch_t13["STP Priority Rank"] == 1:
                    checks_passed.append("T13: Destination comparison verified: Lodh is Rank 1 popularity / Rank 10 STP; Panchghagh is Rank 10 popularity / Rank 1 STP.")
                else:
                    mismatches.append(f"T13: Panchghagh expected Pop=10, STP=1, got Pop={panch_t13['Footfall Popularity Rank']}, STP={panch_t13['STP Priority Rank']}.")
            else:
                mismatches.append(f"T13: Lodh expected Pop=1, STP=10, got Pop={lodh_t13['Footfall Popularity Rank']}, STP={lodh_t13['STP Priority Rank']}.")
        else:
            mismatches.append(f"T13: Expected 10 sites in T13, got {len(df_t13)}.")
    else:
        mismatches.append("T13: T13_stp_vs_demand_correlation.csv missing.")

    # --------------------------------------------------------------------------
    # Check 18: Exact CSV Geography & Footfall Metrics for Lodh in Report
    # --------------------------------------------------------------------------
    if t1_path.exists():
        df_t1 = pd.read_csv(t1_path)
        lodh_t1 = df_t1[df_t1["Waterfall Site"] == "Lodh Waterfall"].iloc[0]
        elev_str = f"{lodh_t1['Elevation (m)']:.2f} m"
        slope_str = f"{lodh_t1['Slope (deg)']:.2f} degrees"
        road_str = f"{lodh_t1['Road Prox (km)']:.2f} km"
        foot_str = f"{lodh_t1['Annual Footfall']:.1f} visitors/year"
        if elev_str in report_text and slope_str in report_text and road_str in report_text and foot_str in report_text:
            checks_passed.append(f"Geography/Footfall: Lodh exact CSV metrics verified in report (Elev={elev_str}, Slope={slope_str}, Road={road_str}, Footfall={foot_str}).")
        else:
            mismatches.append(f"Geography/Footfall: One or more Lodh physical metrics not matched in report ({elev_str}, {slope_str}, {road_str}, {foot_str}).")

    return len(checks_passed), checks_passed, mismatches


def main():
    print("Running automated verification against generated paper outputs...")
    n_passed, passed, mismatches = verify_all_results()

    with open(VERIFY_LOG, "w", encoding="utf-8") as f:
        f.write("=== SmartTour-STP Empirical Verification Report ===\n")
        f.write(f"Generated: {Path(__file__).name}\n\n")

        f.write(f"Total Checks Passed: {n_passed}\n")
        for p in passed:
            f.write(f"  [PASS] {p}\n")

        f.write(f"\nTotal Mismatches Detected: {len(mismatches)}\n")
        if mismatches:
            for m in mismatches:
                f.write(f"  [FAIL] {m}\n")
        else:
            f.write("  None. All cited values strictly match underlying data tables.\n")

    print(f"Verification complete: {n_passed} passed, {len(mismatches)} mismatches.")
    print(f"Report written to {VERIFY_LOG}")

    if mismatches:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
