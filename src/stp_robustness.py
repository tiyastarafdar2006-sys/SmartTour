from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import kendalltau


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
WEIGHTS = np.array([0.25, 0.15, 0.20, 0.20, 0.10, 0.10])


def minmax(values):
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    return np.zeros_like(values) if span == 0 else (values - values.min()) / span


def components(frame):
    elevation = minmax(frame["Elevation"])
    slope = minmax(frame["Slope"])
    attraction = minmax(frame["Attraction_Score"])
    distance = minmax(frame["Distance_to_Nearest_attraction"])
    road = minmax(frame["Road_Proximity"])
    population = minmax(frame["Population_Density"])
    infrastructure = minmax(frame["Infrastructure_Score"])
    crowd = minmax(frame["Crowd_Density(yearly)"])
    social = minmax(frame["Social_Media_Activity"])
    sentiment = minmax(frame["Sentiment_Score"])
    temperature = minmax(frame["Temperature"])
    humidity = minmax(frame["Humidity"])
    wind = minmax(frame["Wind Speed"])

    terrain = 0.5 * elevation + 0.5 * (1 - slope)
    clustering = 0.5 * (1 - distance) + 0.5 * attraction
    infrastructure_c = infrastructure
    accessibility = 0.5 * road + 0.5 * population
    crowdsensing = (crowd + social + sentiment) / 3
    weather = (1 - minmax(np.abs(temperature - 25)) +
               1 - minmax(humidity) +
               1 - minmax(wind)) / 3
    return np.column_stack([terrain, clustering, infrastructure_c, accessibility, crowdsensing, weather])


def site_scores(frame, weights=WEIGHTS):
    comps = components(frame)
    stp = comps @ weights
    temp = pd.DataFrame({"Name": frame["Name"].values, "STP": stp})
    means = temp.groupby("Name")["STP"].mean()
    return means


def rank_sites(values):
    names = list(values.index)
    ranks = rankdata([-values[name] for name in names], method="average")
    return dict(zip(names, ranks))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for variant in ["original_only", "original_plus_documented_external", "all_records"]:
        frame = pd.read_csv(DATA_DIR / f"{variant}.csv")
        reference = site_scores(frame)
        reference_ranks = rank_sites(reference)

        rng = np.random.default_rng(42)
        sampled_ranks = {name: [] for name in reference.index}
        taus = []
        for _ in range(10000):
            weights = rng.dirichlet(WEIGHTS * 50)
            scores = site_scores(frame, weights)
            ranks = rank_sites(scores)
            for name in sampled_ranks:
                sampled_ranks[name].append(ranks[name])
            tau = kendalltau(
                [reference_ranks[name] for name in reference.index],
                [ranks[name] for name in reference.index],
            ).statistic
            taus.append(float(tau))

        perturbation_weights = []
        for index in range(6):
            for factor in (0.8, 1.2):
                weights = WEIGHTS.copy()
                weights[index] *= factor
                weights /= weights.sum()
                perturbation_weights.append(weights)
        equal = np.ones(6) / 6
        perturbation_weights.append(equal)

        perturbation_ranks = {name: [] for name in reference.index}
        perturbation_taus = []
        for weights in perturbation_weights:
            ranks = rank_sites(site_scores(frame, weights))
            for name in perturbation_ranks:
                perturbation_ranks[name].append(ranks[name])
            perturbation_taus.append(float(kendalltau(
                [reference_ranks[name] for name in reference.index],
                [ranks[name] for name in reference.index],
            ).statistic))

        for name in reference.index:
            monte = np.asarray(sampled_ranks[name])
            pert = np.asarray(perturbation_ranks[name])
            all_rows.append({
                "Variant": variant,
                "Site": name,
                "Reference_STP": float(reference[name]),
                "Reference_Rank": float(reference_ranks[name]),
                "Dirichlet_Median_Rank": float(np.median(monte)),
                "Dirichlet_P05_Rank": float(np.percentile(monte, 5)),
                "Dirichlet_P95_Rank": float(np.percentile(monte, 95)),
                "Dirichlet_Probability_Top1": float(np.mean(monte == 1)),
                "Dirichlet_Probability_Bottom1": float(np.mean(monte == len(reference))),
                "Perturbation_Median_Rank": float(np.median(pert)),
                "Perturbation_P05_Rank": float(np.percentile(pert, 5)),
                "Perturbation_P95_Rank": float(np.percentile(pert, 95)),
                "Dirichlet_Mean_Kendall_Tau": float(np.mean(taus)),
                "Perturbation_Mean_Kendall_Tau": float(np.mean(perturbation_taus)),
            })

    pd.DataFrame(all_rows).to_csv(RESULTS / "stp_rank_robustness.csv", index=False)


if __name__ == "__main__":
    main()
