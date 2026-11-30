from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
frame = pd.read_csv(ROOT / "data" / "processed" / "original_only.csv")
target = "Crowd_Density(yearly)"
drop = ["Name", "data_origin", target]
features = [c for c in frame.columns if c not in drop]
rows = []
for seed in range(10):
    X_train, X_test, y_train, y_test = train_test_split(
        frame[features], frame[target], test_size=0.2, random_state=seed, stratify=frame["Name"])
    model = make_pipeline(SimpleImputer(strategy="median"),
                          StandardScaler(),
                          Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    imp = permutation_importance(model, X_test, y_test, n_repeats=20,
                                 random_state=seed, scoring="r2")
    for feature, mean, std in zip(features, imp.importances_mean, imp.importances_std):
        rows.append({"Feature": feature, "Seed": seed,
                     "Importance": float(mean), "Std": float(std)})
per_seed = pd.DataFrame(rows)
summary = per_seed.groupby("Feature")["Importance"].agg(
    Mean="mean", SD="std").reset_index()
summary["CI_low"] = summary["Mean"] - 1.96 * summary["SD"]
summary["CI_high"] = summary["Mean"] + 1.96 * summary["SD"]
summary.to_csv(ROOT / "results" / "feature_importance.csv", index=False)
