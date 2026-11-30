"""
STP (Sustainable Tourism Potential) Mathematical Formulation & Implementation
=============================================================================
Reference paper:
  Bhattacharjee, Sarkar, De (2026), "SmartTour", Information Technology & Tourism 28:24.

Equation:
  STP(k) = w1*T + w2*C + w3*I + w4*R + w5*M + w6*W
  where:
    w1=0.25 (Terrain), w2=0.15 (Clustering), w3=0.20 (Infrastructure),
    w4=0.20 (Accessibility), w5=0.10 (Crowdsensing), w6=0.10 (Weather comfort)
    sum(w_i) = 1.0

Components:
  - T Terrain        = 0.5 * minmax(Elevation) + 0.5 * (1 - minmax(Slope))
  - C Clustering     = 0.5 * (1 - minmax(Distance_to_Nearest_attraction))
                       + 0.5 * minmax(Attraction_Score)
  - I Infrastructure = minmax(Infrastructure_Score)
  - R Accessibility  = mean(minmax(Road_Proximity), minmax(Population_Density))
  - M Crowdsensing   = mean(minmax(Crowd_Density(yearly)),
                            minmax(Social_Media_Activity), minmax(Sentiment_Score))
  - W Weather comfort= mean(1 - minmax(|Temperature - 25|),
                            1 - minmax(Humidity), 1 - minmax(Wind Speed))

Strict Normalization Rule:
  All min/max statistics are calculated exclusively from the training split.
  Test split evaluations are scaled with training min/max and clipped to [0, 1].
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


CONFIG_PATH = Path(__file__).parent / "stp_config.json"


def load_stp_config(config_path: Optional[Union[str, Path]] = None) -> Dict:
    """Loads STP configuration parameters, weights, and assumptions from JSON."""
    path = Path(config_path) if config_path else CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"STP config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class STPComputer:
    """
    Computes Sustainable Tourism Potential (STP) scores and categorical classes.
    Enforces leak-free min-max normalization fitted strictly on training data.
    """

    def __init__(
        self,
        config_or_path: Optional[Union[Dict, str, Path]] = None,
        invert_road_proximity: Optional[bool] = None,
        weights: Optional[Dict[str, float]] = None
    ):
        if isinstance(config_or_path, dict):
            self.config = config_or_path
        else:
            self.config = load_stp_config(config_or_path)

        if weights is not None:
            self.weights = dict(weights)
        else:
            self.weights = dict(self.config.get("weights", {
                "T": 0.25, "C": 0.15, "I": 0.20, "R": 0.20, "M": 0.10, "W": 0.10
            }))
        self.classification_thresholds = self.config.get("classification_thresholds", {
            "low_cutoff": 0.33, "high_cutoff": 0.66, "class_labels": ["Low", "Moderate", "High"]
        })
        self.norm_rules = self.config.get("normalization_rules", {
            "fit_on_train_only": True,
            "clip_test_to_unit_interval": True,
            "normalize_components_to_unit_interval": True
        })

        if invert_road_proximity is not None:
            self.invert_road_proximity = bool(invert_road_proximity)
        elif "road_proximity_config" in self.config:
            self.invert_road_proximity = bool(self.config["road_proximity_config"].get("invert_road_proximity", False))
        else:
            self.invert_road_proximity = bool(self.config.get("invert_road_proximity", False))

        # Statistics fitted on training data
        self.raw_min_: Dict[str, float] = {}
        self.raw_max_: Dict[str, float] = {}
        self.comp_min_: Dict[str, float] = {}
        self.comp_max_: Dict[str, float] = {}
        self.is_fitted: bool = False

    def _minmax_series(self, values: np.ndarray, feature_name: str) -> np.ndarray:
        """Scales an array using fitted min/max and clips to [0, 1]."""
        mn = self.raw_min_[feature_name]
        mx = self.raw_max_[feature_name]
        denom = mx - mn
        if denom < 1e-9:
            denom = 1.0
        scaled = (values - mn) / denom
        if self.norm_rules.get("clip_test_to_unit_interval", True):
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled

    def fit(self, df_train: pd.DataFrame) -> "STPComputer":
        """
        Fits min and max statistics for all raw features and intermediate
        components strictly on the training partition.
        """
        required_cols = [
            "Elevation", "Slope", "Temperature", "Humidity", "Wind Speed",
            "Population_Density", "Attraction_Score", "Distance_to_Nearest_attraction",
            "Road_Proximity", "Infrastructure_Score", "Social_Media_Activity",
            "Sentiment_Score", "Crowd_Density(yearly)"
        ]
        missing = [c for c in required_cols if c not in df_train.columns]
        if missing:
            raise ValueError(f"Training dataframe is missing required columns: {missing}")

        # Compute raw feature extrema
        for col in required_cols:
            self.raw_min_[col] = float(df_train[col].min())
            self.raw_max_[col] = float(df_train[col].max())

        # Temperature comfort deviation |Temp - 25|
        temp_dev = (df_train["Temperature"] - 25.0).abs().values
        self.raw_min_["temp_dev_25"] = float(np.min(temp_dev))
        self.raw_max_["temp_dev_25"] = float(np.max(temp_dev))

        # Compute unnormalized components on train to determine component min/max
        T_raw = 0.5 * self._minmax_series(df_train["Elevation"].values, "Elevation") + \
                0.5 * (1.0 - self._minmax_series(df_train["Slope"].values, "Slope"))

        C_raw = 0.5 * (1.0 - self._minmax_series(df_train["Distance_to_Nearest_attraction"].values, "Distance_to_Nearest_attraction")) + \
                0.5 * self._minmax_series(df_train["Attraction_Score"].values, "Attraction_Score")

        I_raw = self._minmax_series(df_train["Infrastructure_Score"].values, "Infrastructure_Score")

        if self.invert_road_proximity:
            road_scaled_tr = 1.0 - self._minmax_series(df_train["Road_Proximity"].values, "Road_Proximity")
        else:
            road_scaled_tr = self._minmax_series(df_train["Road_Proximity"].values, "Road_Proximity")
        R_raw = 0.5 * road_scaled_tr + 0.5 * self._minmax_series(df_train["Population_Density"].values, "Population_Density")

        M_raw = (self._minmax_series(df_train["Crowd_Density(yearly)"].values, "Crowd_Density(yearly)") +
                 self._minmax_series(df_train["Social_Media_Activity"].values, "Social_Media_Activity") +
                 self._minmax_series(df_train["Sentiment_Score"].values, "Sentiment_Score")) / 3.0

        w_dev = self._minmax_series(temp_dev, "temp_dev_25")
        w_hum = self._minmax_series(df_train["Humidity"].values, "Humidity")
        w_wnd = self._minmax_series(df_train["Wind Speed"].values, "Wind Speed")
        W_raw = ((1.0 - w_dev) + (1.0 - w_hum) + (1.0 - w_wnd)) / 3.0

        comps = {"T": T_raw, "C": C_raw, "I": I_raw, "R": R_raw, "M": M_raw, "W": W_raw}
        for k, v in comps.items():
            self.comp_min_[k] = float(np.min(v))
            self.comp_max_[k] = float(np.max(v))

        self.is_fitted = True
        return self

    def compute_components(
        self,
        df: pd.DataFrame,
        override_crowd: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Computes the 6 STP components for a dataset using fitted training statistics.
        Optionally allows overriding Crowd_Density(yearly) with predicted values (for E3).
        """
        if not self.is_fitted:
            raise RuntimeError("STPComputer must be fitted on training data before computing components.")

        elev = self._minmax_series(df["Elevation"].values, "Elevation")
        slp = self._minmax_series(df["Slope"].values, "Slope")
        T = 0.5 * elev + 0.5 * (1.0 - slp)

        dist_att = self._minmax_series(df["Distance_to_Nearest_attraction"].values, "Distance_to_Nearest_attraction")
        att_scr = self._minmax_series(df["Attraction_Score"].values, "Attraction_Score")
        C = 0.5 * (1.0 - dist_att) + 0.5 * att_scr

        I = self._minmax_series(df["Infrastructure_Score"].values, "Infrastructure_Score")

        if self.invert_road_proximity:
            road_prox = 1.0 - self._minmax_series(df["Road_Proximity"].values, "Road_Proximity")
        else:
            road_prox = self._minmax_series(df["Road_Proximity"].values, "Road_Proximity")
        pop_dens = self._minmax_series(df["Population_Density"].values, "Population_Density")
        R = 0.5 * road_prox + 0.5 * pop_dens

        if override_crowd is not None:
            crowd_arr = np.asarray(override_crowd, dtype=float)
        else:
            crowd_arr = df["Crowd_Density(yearly)"].values

        crowd_norm = self._minmax_series(crowd_arr, "Crowd_Density(yearly)")
        soc_norm = self._minmax_series(df["Social_Media_Activity"].values, "Social_Media_Activity")
        sent_norm = self._minmax_series(df["Sentiment_Score"].values, "Sentiment_Score")
        M = (crowd_norm + soc_norm + sent_norm) / 3.0

        temp_dev = (df["Temperature"] - 25.0).abs().values
        w_dev = self._minmax_series(temp_dev, "temp_dev_25")
        w_hum = self._minmax_series(df["Humidity"].values, "Humidity")
        w_wnd = self._minmax_series(df["Wind Speed"].values, "Wind Speed")
        W = ((1.0 - w_dev) + (1.0 - w_hum) + (1.0 - w_wnd)) / 3.0

        components = {"T": T, "C": C, "I": I, "R": R, "M": M, "W": W}

        # Normalize components to [0, 1] using training component min/max
        if self.norm_rules.get("normalize_components_to_unit_interval", True):
            for k in components:
                c_min = self.comp_min_[k]
                c_max = self.comp_max_[k]
                denom = c_max - c_min if (c_max - c_min) > 1e-9 else 1.0
                normed = (components[k] - c_min) / denom
                components[k] = np.clip(normed, 0.0, 1.0)

        return components

    def compute_stp(
        self,
        df: pd.DataFrame,
        weights: Optional[Dict[str, float]] = None,
        override_crowd: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Computes composite STP = sum(w_i * Component_i).
        Returns (stp_values, components_dict).
        """
        w = dict(weights) if weights is not None else self.weights
        w_sum = sum(w.values())
        if abs(w_sum - 1.0) > 1e-4:
            # Renormalize to ensure sum = 1.0
            w = {k: v / w_sum for k, v in w.items()}

        comps = self.compute_components(df, override_crowd=override_crowd)
        stp = (
            w["T"] * comps["T"] +
            w["C"] * comps["C"] +
            w["I"] * comps["I"] +
            w["R"] * comps["R"] +
            w["M"] * comps["M"] +
            w["W"] * comps["W"]
        )
        stp = np.clip(stp, 0.0, 1.0)
        return stp, comps

    def stp_class(self, stp_values: np.ndarray) -> np.ndarray:
        """
        Assigns categorical STP classes:
          Low:      STP < low_cutoff (0.33)
          Moderate: low_cutoff <= STP <= high_cutoff (0.33 to 0.66)
          High:     STP > high_cutoff (> 0.66)
        """
        low = self.classification_thresholds.get("low_cutoff", 0.33)
        high = self.classification_thresholds.get("high_cutoff", 0.66)
        labels = self.classification_thresholds.get("class_labels", ["Low", "Moderate", "High"])

        classes = np.empty(len(stp_values), dtype=object)
        classes[stp_values < low] = labels[0]
        classes[(stp_values >= low) & (stp_values <= high)] = labels[1]
        classes[stp_values > high] = labels[2]
        return classes

    def compute_site_summary(
        self,
        df: pd.DataFrame,
        stp_values: np.ndarray,
        comps: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Computes per-site mean STP, component breakdowns, and class assignment.
        """
        summary_df = df.copy()
        summary_df["STP"] = stp_values
        summary_df["STP_Class"] = self.stp_class(stp_values)
        for k, v in comps.items():
            summary_df[f"Comp_{k}"] = v

        agg_dict = {
            "STP": ["mean", "std", "min", "max"],
            "Comp_T": "mean",
            "Comp_C": "mean",
            "Comp_I": "mean",
            "Comp_R": "mean",
            "Comp_M": "mean",
            "Comp_W": "mean"
        }
        if "data_origin" in summary_df.columns:
            agg_dict["data_origin"] = "first"

        site_grp = summary_df.groupby("Name").agg(agg_dict)
        site_grp.columns = [
            "STP_mean", "STP_std", "STP_min", "STP_max",
            "T_mean", "C_mean", "I_mean", "R_mean", "M_mean", "W_mean"
        ] + (["data_origin"] if "data_origin" in summary_df.columns else [])

        site_grp["STP_Class"] = self.stp_class(site_grp["STP_mean"].values)
        site_grp = site_grp.sort_values(by="STP_mean", ascending=False)
        site_grp["Rank"] = range(1, len(site_grp) + 1)
        return site_grp

