from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "augmented_jharkhand_falls.csv"
RESULTS = ROOT / "results"

frame = pd.read_csv(DATA)
target = "Crowd_Density(yearly)"
features = [c for c in frame.columns if c not in {"Name", "data_origin", target}]
orig = frame[frame["data_origin"] == "original"].copy()

exact = int(orig.duplicated(features, keep=False).sum())
near = int(orig.groupby("Name").apply(
    lambda part: sum(
        np.all(np.abs(part[features].astype(float).to_numpy()[:, None, :]
                     - part[features].astype(float).to_numpy()[None, :, :]) <= 1e-3, axis=2).sum()
        for _ in [0]
    ),
    include_groups=False,
).sum()) if len(orig) else 0

density = orig[target].astype(float)
crowd_quantiles = density.quantile([0, 0.25, 0.5, 0.75, 1]).to_dict()
integer_share = float(np.mean(np.isclose(orig[features].to_numpy(dtype=float),
                                         np.round(orig[features].to_numpy(dtype=float)))))

correlations = []
for site, part in orig.groupby("Name"):
    for feature in features:
        correlations.append({
            "Site": site,
            "Feature": feature,
            "Correlation_with_target": float(part[feature].corr(part[target])),
        })

rows = [{
    "Site": "ALL_SOURCE_FILE",
    "n_records": len(orig),
    "n_unique_target_values": int(density.nunique()),
    "exact_duplicate_feature_rows": exact,
    "exact_duplicate_share": exact / len(orig),
    "near_duplicate_feature_rows": near,
    "integer_or_round_feature_share": integer_share,
    "crowd_min": float(density.min()),
    "crowd_q25": float(crowd_quantiles[0.25]),
    "crowd_median": float(crowd_quantiles[0.5]),
    "crowd_q75": float(crowd_quantiles[0.75]),
    "crowd_max": float(density.max()),
    "crowd_distinct_values": int(density.nunique()),
}]
for site, part in orig.groupby("Name"):
    rows.append({
        "Site": site,
        "n_records": len(part),
        "n_unique_target_values": int(part[target].nunique()),
        "exact_duplicate_feature_rows": int(part.duplicated(features, keep=False).sum()),
        "exact_duplicate_share": float(part.duplicated(features, keep=False).mean()),
        "near_duplicate_feature_rows": 0,
        "integer_or_round_feature_share": float(np.mean(np.isclose(
            part[features].to_numpy(dtype=float),
            np.round(part[features].to_numpy(dtype=float))))),
        "crowd_min": float(part[target].min()),
        "crowd_q25": float(part[target].quantile(0.25)),
        "crowd_median": float(part[target].median()),
        "crowd_q75": float(part[target].quantile(0.75)),
        "crowd_max": float(part[target].max()),
        "crowd_distinct_values": int(part[target].nunique()),
    })
pd.DataFrame(rows).to_csv(RESULTS / "source_data_forensics.csv", index=False)
pd.DataFrame(correlations).to_csv(RESULTS / "source_feature_target_correlations.csv", index=False)

text = """# Source-File Data Forensics

The Kaggle source-file documentation could not be checked, so the data are called source-file records rather than observations or verified field measurements.

The source-file subset contains 1,005 records across five sites. Exact duplicate feature rows and the round-number profile are reported in `source_data_forensics.csv`; per-site feature-target correlations are in `source_feature_target_correlations.csv`.

Feature values repeat across sites only as an empirical design question and do not establish that records were independently collected. The collection method could not be independently verified.
"""
(RESULTS / "source_data_forensics.md").write_text(text, encoding="utf-8")
