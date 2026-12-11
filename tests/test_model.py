import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from premium.data import DATA_PATH, LABELS, ROOT, TARGET, digest, generate, load_clean
from premium.features import FeatureEngineer, RAW_FEATURES, city_tier
from premium.train import metrics


def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(generate(200, seed=42), generate(200, seed=42))
    assert not generate(200, seed=42).equals(generate(200, seed=43))


@pytest.mark.parametrize("age,expected", [(18,"18_29"),(29,"18_29"),(30,"30_44"),
                                         (44,"30_44"),(45,"45_59"),(59,"45_59"),(60,"60_plus")])
def test_engineering_boundaries(age, expected):
    row = dict(age=age, weight=120, height=2, income_lpa=10, smoker=True,
               city=" Bangalore ", occupation=" PRIVATE_JOB ")
    result = FeatureEngineer().fit_transform(pd.DataFrame([row])).iloc[0]
    assert result.bmi == 30
    assert result.age_group == expected
    assert result.lifestyle_risk == "smoker_bmi_ge30"
    assert result.city_tier == "tier_1_demo"
    assert result.occupation == "private_job"
    assert city_tier("Unlisted City") == "other_or_unknown"


def test_features_do_not_mutate_input_or_use_target():
    frame = generate(100).iloc[:10]
    before = frame.copy(deep=True)
    engineered = FeatureEngineer().fit_transform(frame)
    pd.testing.assert_frame_equal(frame, before)
    assert TARGET not in engineered
    with pytest.raises(ValueError):
        FeatureEngineer().fit_transform(frame.drop(columns="city"))


def test_split_and_imputation_leakage_guards():
    frame = load_clean()
    split = json.loads((ROOT / "reports" / "split_indices.json").read_text())
    assert not set(split["train"]) & set(split["test"])
    assert len(split["train"]) + len(split["test"]) == len(frame)
    assert frame.duplicated().sum() == 0
    assert split["dataset_sha256"] == digest(DATA_PATH)
    pipeline = joblib.load(ROOT / "artifacts" / "pipeline.joblib")
    training_features = pipeline.named_steps["features"].transform(frame.iloc[split["train"]])
    medians = training_features[["age", "bmi", "income_lpa"]].median().to_numpy()
    fitted = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"].statistics_
    np.testing.assert_allclose(fitted, medians)


def test_reported_metrics_and_selection_are_real():
    frame = load_clean()
    metadata = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
    split = json.loads((ROOT / "reports" / "split_indices.json").read_text())
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    assert set(comparison.model) == {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
    assert metadata["estimator"] == comparison.loc[comparison.cv_f1_macro_mean.idxmax(), "model"]
    pipeline = joblib.load(ROOT / "artifacts" / "pipeline.joblib")
    held_out = frame.iloc[split["test"]]
    predictions = pipeline.predict(held_out[RAW_FEATURES])
    assert metrics(held_out[TARGET], predictions) == pytest.approx(metadata["test_metrics"])
    probabilities = pipeline.predict_proba(held_out[RAW_FEATURES])
    assert probabilities.shape == (len(held_out), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all() and (probabilities <= 1).all()
    assert metadata["pipeline_sha256"] == digest(ROOT / "artifacts" / "pipeline.joblib")


def test_serialization_round_trip(tmp_path):
    pipeline = joblib.load(ROOT / "artifacts" / "pipeline.joblib")
    rows = load_clean()[RAW_FEATURES].iloc[:20]
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(pipeline.predict_proba(rows), restored.predict_proba(rows))
