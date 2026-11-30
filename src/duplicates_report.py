from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
frame = pd.read_csv(ROOT / "augmented_jharkhand_falls.csv")
target = "Crowd_Density(yearly)"
features = [c for c in frame.columns if c not in {"Name", "data_origin", target}]
rows = []
for site, part in frame.groupby("Name"):
    x = part[features].to_numpy(dtype=float)
    exact = int(part.duplicated(features, keep=False).sum())
    near = 0
    near_duplicate_rows = set()
    if len(x):
        diff = np.max(np.abs(x[:, None, :] - x[None, :, :]), axis=2)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                if diff[i, j] <= 1e-3:
                    near += 1
                    near_duplicate_rows.update((i, j))
    rows.append({
        "Site": site,
        "n_rows": len(part),
        "exact_duplicate_feature_rows": exact,
        "near_duplicate_pairs_1e-3": near,
        "near_duplicate_records_1e-3": len(near_duplicate_rows),
        "near_duplicate_share_1e-3": len(near_duplicate_rows) / len(part) if len(part) else 0,
        "exact_duplicate_share": exact / len(part),
    })
pd.DataFrame(rows).to_csv(ROOT / "results" / "duplicates_report.csv", index=False)
