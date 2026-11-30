from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, permutation_test, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

WEIGHTS = np.array([0.25, 0.15, 0.20, 0.20, 0.10, 0.10])


def minmax(series):
    values = np.asarray(series, dtype=float)
    span = values.max() - values.min()
    return np.zeros_like(values) if span == 0 else (values - values.min()) / span


def stp(frame):
    terrain = 0.5 * minmax(frame["Elevation"]) + 0.5 * (1 - minmax(frame["Slope"]))
    clustering = 0.5 * (1 - minmax(frame["Distance_to_Nearest_attraction"])) + 0.5 * minmax(frame["Attraction_Score"])
    accessibility = 0.5 * minmax(frame["Road_Proximity"]) + 0.5 * minmax(frame["Population_Density"])
    crowdsensing = (minmax(frame["Crowd_Density(yearly)"]) + minmax(frame["Social_Media_Activity"]) + minmax(frame["Sentiment_Score"])) / 3
    weather = (
        1 - minmax(np.abs(frame["Temperature"].to_numpy(dtype=float) - 25.0))
        + 1 - minmax(frame["Humidity"])
        + 1 - minmax(frame["Wind Speed"])
    ) / 3
    components = np.column_stack([
        terrain, clustering, minmax(frame["Infrastructure_Score"]),
        accessibility, crowdsensing, weather,
    ])
    return components @ WEIGHTS


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in ["original_only", "original_plus_documented_external", "all_records"]:
        frame = pd.read_csv(DATA_DIR / f"{variant}.csv")
        temp = pd.DataFrame({
            "Name": frame["Name"],
            "STP": stp(frame),
            "Footfall": frame["Crowd_Density(yearly)"],
        })
        site = temp.groupby("Name")[["STP", "Footfall"]].mean()
        stp_values = site["STP"].to_numpy()
        footfall_values = site["Footfall"].to_numpy()
        rho, rho_p = spearmanr(stp_values, footfall_values)
        tau, tau_p = kendalltau(stp_values, footfall_values)

        rng = np.random.default_rng(42)
        bootstrap_rho = []
        bootstrap_tau = []
        names = site.index.to_numpy()
        for _ in range(2000):
            chosen = rng.choice(len(names), size=len(names), replace=True)
            b_stp = stp_values[chosen]
            b_foot = footfall_values[chosen]
            if len(np.unique(b_stp)) < 2 or len(np.unique(b_foot)) < 2:
                continue
            bootstrap_rho.append(spearmanr(b_stp, b_foot).statistic)
            bootstrap_tau.append(kendalltau(b_stp, b_foot).statistic)
        perm = permutation_test(
            (stp_values, footfall_values),
            lambda x, y: spearmanr(x, y).statistic,
            permutation_type="pairings",
            n_resamples=2000,
            random_state=42,
        )
        rows.append({
            "Variant": variant,
            "n_sites": len(site),
            "Spearman_rho": float(rho),
            "Spearman_p": float(rho_p),
            "Spearman_rho_CI_lower": float(np.percentile(bootstrap_rho, 2.5)),
            "Spearman_rho_CI_upper": float(np.percentile(bootstrap_rho, 97.5)),
            "Kendall_tau": float(tau),
            "Kendall_p": float(tau_p),
            "Kendall_tau_CI_lower": float(np.percentile(bootstrap_tau, 2.5)),
            "Kendall_tau_CI_upper": float(np.percentile(bootstrap_tau, 97.5)),
            "Permutation_p": float(perm.pvalue),
            "Power_note": "n=10 sites gives low power.",
        })
    pd.DataFrame(rows).to_csv(RESULTS / "stp_vs_footfall_corr.csv", index=False)


if __name__ == "__main__":
    main()
