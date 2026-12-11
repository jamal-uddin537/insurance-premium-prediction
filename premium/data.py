"""Generate reproducible demonstration data; never describe it as observed data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from premium.features import OCCUPATIONS, RAW_FEATURES, TIER_1

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_demo.csv"
TARGET = "premium_category"
SEED = 42
LABELS = ["Low", "Medium", "High"]


def generate(n=6000, seed=SEED):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 81, n)
    height = np.round(np.clip(rng.normal(1.69, 0.10, n), 1.35, 2.05), 2)
    bmi = np.clip(rng.normal(25.5, 5.0, n), 15, 48)
    weight = np.round(bmi * height**2, 2)
    bmi = weight / height**2
    income = np.round(np.clip(rng.lognormal(2.1, 0.8, n), 0.5, 150), 2)
    smoker = rng.random(n) < 0.22
    city = rng.choice(["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad",
                       "Pune", "Jaipur", "Lucknow", "Indore", "Mysuru", "Kochi"], n)
    occupation = rng.choice(OCCUPATIONS, n)
    # Entirely invented coefficients and cutoffs. Noise prevents perfect labels.
    score = (0.035 * (age - 35) + 0.10 * (bmi - 25) + 1.7 * smoker
             + 0.18 * np.log1p(income)
             + 0.2 * np.array([c.casefold() in TIER_1 for c in city])
             + 0.25 * (occupation == "business_owner")
             + 0.10 * (occupation == "freelancer") + rng.normal(0, 0.75, n))
    labels = np.where(score < 0.8, "Low", np.where(score < 2.0, "Medium", "High"))
    frame = pd.DataFrame(dict(age=age, weight=weight, height=height, income_lpa=income,
                              smoker=smoker, city=city, occupation=occupation,
                              premium_category=labels))
    # Controlled data-quality exercises, added after label generation.
    for column in ["weight", "income_lpa", "city"]:
        frame.loc[rng.choice(n, int(n * 0.02), replace=False), column] = np.nan
    return pd.concat([frame, frame.iloc[:30]], ignore_index=True)


def load_clean(path=DATA_PATH):
    frame = pd.read_csv(path)
    required = RAW_FEATURES + [TARGET]
    if list(frame.columns) != required or not set(frame[TARGET]).issubset(LABELS):
        raise ValueError("Unexpected dataset schema or labels")
    # Identical records must not occur on both sides of the split.
    return frame.drop_duplicates().reset_index(drop=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate()
    frame.to_csv(args.output, index=False, lineterminator="\n")
    print(json.dumps({"dataset_kind": "synthetic_demonstration", "rows": len(frame),
                      "sha256": digest(args.output), "seed": SEED}, indent=2))


if __name__ == "__main__":
    main()
