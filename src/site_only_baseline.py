from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score


ROOT = Path(__file__).resolve().parents[1]
frame = pd.read_csv(ROOT / "data" / "processed" / "original_only.csv")
target = "Crowd_Density(yearly)"
X = frame[["Name"]]
y = frame[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=X["Name"])
model = make_pipeline(ColumnTransformer([("site", OneHotEncoder(handle_unknown="ignore"), ["Name"])],
                                        remainder="drop"),
                      DecisionTreeRegressor(random_state=0))
model.fit(X_train, y_train)
pd.DataFrame([{
    "Variant": "original_only",
    "Model": "Site Identity Only",
    "R2": r2_score(y_test, model.predict(X_test)),
}]).to_csv(ROOT / "results" / "site_only_baseline.csv", index=False)
