from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "processed"
WEIGHTS = np.array([0.25, 0.15, 0.20, 0.20, 0.10, 0.10])


def minmax(values):
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    return np.zeros_like(values) if span == 0 else (values - values.min()) / span


def stp(frame):
    t = 0.5 * minmax(frame["Elevation"]) + 0.5 * (1 - minmax(frame["Slope"]))
    c = 0.5 * (1 - minmax(frame["Distance_to_Nearest_attraction"])) + 0.5 * minmax(frame["Attraction_Score"])
    i = minmax(frame["Infrastructure_Score"])
    r = 0.5 * minmax(frame["Road_Proximity"]) + 0.5 * minmax(frame["Population_Density"])
    m = (minmax(frame["Crowd_Density(yearly)"]) + minmax(frame["Social_Media_Activity"]) + minmax(frame["Sentiment_Score"])) / 3
    w = (
        1 - minmax(np.abs(frame["Temperature"].to_numpy(dtype=float) - 25))
        + 1 - minmax(frame["Humidity"])
        + 1 - minmax(frame["Wind Speed"])
    ) / 3
    return np.column_stack([t, c, i, r, m, w])


def ranking(scores):
    means = pd.DataFrame({"Name": scores[:, 0] if scores.ndim == 2 and scores.shape[1] == 1 else []})


def site_scores(frame, weights):
    components = stp(frame)
    temp = pd.DataFrame({"Name": frame["Name"].values, "STP": components @ weights})
    return temp.groupby("Name")["STP"].mean()


def ranks(values):
    order = sorted(values.index, key=lambda name: (-values[name], name))
    return {name: rank for rank, name in enumerate(order, start=1)}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in ["original_only", "all_records"]:
        frame = pd.read_csv(DATA / f"{variant}.csv")
        reference = site_scores(frame, WEIGHTS)
        reference_ranks = ranks(reference)
        perturb_ranks = {name: [] for name in reference.index}
        tau_values = []
        perturb_tau = []

        perturbations = []
        for index in range(6):
            for factor in (0.8, 1.2):
                candidate = WEIGHTS.copy()
                candidate[index] *= factor
                perturbations.append(candidate / candidate.sum())
        perturbations.append(np.ones(6) / 6)
        for candidate in perturbations:
            candidate_scores = site_scores(frame, candidate)
            candidate_ranks = ranks(candidate_scores)
            perturb_tau.append(kendalltau(
                [reference_ranks[name] for name in reference.index],
                [candidate_ranks[name] for name in reference.index],
            ).statistic)
            for name in perturb_ranks:
                perturb_ranks[name].append(candidate_ranks[name])

        for concentration in (20, 50):
            rng = np.random.default_rng(42)
            monte_ranks = {name: [] for name in reference.index}
            concentration_tau = []
            for _ in range(10000):
                candidate = rng.dirichlet(WEIGHTS * concentration)
                candidate_scores = site_scores(frame, candidate)
                candidate_ranks = ranks(candidate_scores)
                concentration_tau.append(kendalltau(
                    [reference_ranks[name] for name in reference.index],
                    [candidate_ranks[name] for name in reference.index],
                ).statistic)
                for name in monte_ranks:
                    monte_ranks[name].append(candidate_ranks[name])

            for name in reference.index:
                monte = np.asarray(monte_ranks[name])
                pert = np.asarray(perturb_ranks[name])
                rows.append({
                    "Variant": variant,
                    "Concentration": concentration,
                    "Site": name,
                    "Reference_STP": float(reference[name]),
                    "Reference_Rank": float(reference_ranks[name]),
                    "Median_Rank": float(np.median(monte)),
                    "P05_Rank": float(np.percentile(monte, 5)),
                    "P95_Rank": float(np.percentile(monte, 95)),
                    "Probability_Top1": float(np.mean(monte == 1)),
                    "Probability_Bottom1": float(np.mean(monte == len(reference))),
                    "Perturbation_Median_Rank": float(np.median(pert)),
                    "Perturbation_P05_Rank": float(np.percentile(pert, 5)),
                    "Perturbation_P95_Rank": float(np.percentile(pert, 95)),
                    "Mean_Kendall_Tau_Dirichlet": float(np.mean(concentration_tau)),
                    "Mean_Kendall_Tau_Perturbation": float(np.mean(perturb_tau)),
                })

    pd.DataFrame(rows).to_csv(RESULTS / "stp_rank_robustness.csv", index=False)


if __name__ == "__main__":
    main()
