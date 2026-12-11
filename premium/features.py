"""Stateless feature engineering shared by training and API inference."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = ["age", "weight", "height", "income_lpa", "smoker", "city", "occupation"]
OCCUPATIONS = ["private_job", "government_job", "business_owner", "freelancer",
               "student", "retired", "unemployed"]
# These are explicit demo groupings, NOT an official Indian city classification.
TIER_1 = {"mumbai", "delhi", "bengaluru", "chennai", "kolkata", "hyderabad"}
TIER_2 = {"pune", "jaipur", "lucknow", "indore"}
NUMERIC = ["age", "bmi", "income_lpa"]
CATEGORICAL = ["smoker", "age_group", "lifestyle_risk", "city_tier", "occupation"]


def normalize_city(value):
    if pd.isna(value):
        return ""
    name = " ".join(str(value).strip().casefold().split())
    return {"bangalore": "bengaluru", "new delhi": "delhi"}.get(name, name)


def city_tier(value):
    name = normalize_city(value)
    if name in TIER_1:
        return "tier_1_demo"
    if name in TIER_2:
        return "tier_2_demo"
    return "other_or_unknown"


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """No learned statistics here; imputers and scalers are fitted downstream."""

    def fit(self, X, y=None):
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        missing = set(RAW_FEATURES) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        output = frame[["age", "income_lpa", "occupation"]].copy()
        output["bmi"] = frame["weight"] / frame["height"] ** 2
        output["age_group"] = np.select(
            [frame.age < 30, frame.age < 45, frame.age < 60, frame.age >= 60],
            ["18_29", "30_44", "45_59", "60_plus"], default="unknown")
        output["smoker"] = frame.smoker.map({True: "yes", False: "no"}).fillna("unknown")
        # A teaching interaction feature, not a clinical risk assessment.
        output["lifestyle_risk"] = np.select(
            [output.smoker.eq("yes") & output.bmi.ge(30), output.smoker.eq("yes") & output.bmi.notna(),
             output.smoker.eq("no") & output.bmi.ge(30),
             output.smoker.eq("no") & output.bmi.notna()],
            ["smoker_bmi_ge30", "smoker_other_bmi", "nonsmoker_bmi_ge30", "nonsmoker_other_bmi"],
            default="unknown")
        output["city_tier"] = frame.city.map(city_tier)
        output["occupation"] = output.occupation.fillna("unknown").str.strip().str.casefold()
        return output[NUMERIC + CATEGORICAL]
