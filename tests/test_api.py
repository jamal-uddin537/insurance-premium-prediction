import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
import joblib
import pandas as pd

from premium.api import create_app
from premium.data import ROOT


@pytest.fixture
def applicant():
    return dict(age=35, weight=72.0, height=1.75, income_lpa=12.0,
                smoker=False, city="Pune", occupation="private_job")


@pytest.fixture
def client():
    with TestClient(create_app()) as client:
        yield client


def test_all_endpoints(client, applicant):
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["model_loaded"]
    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["dataset_kind"] == "synthetic_demonstration"
    result = client.post("/predict", json=applicant)
    assert result.status_code == 200
    body = result.json()
    assert body["predicted_category"] in ["Low", "Medium", "High"]
    assert set(body["probabilities"]) == {"Low", "Medium", "High"}
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    assert body["model_version"] == info.json()["model_version"]
    assert "synthetic" in body["warning"].lower()
    assert client.get("/docs").status_code == 200
    assert len(client.get("/openapi.json").json()["paths"]) == 4


def test_saved_model_matches_api(client, applicant):
    pipeline = joblib.load(ROOT / "artifacts" / "pipeline.joblib")
    frame = pd.DataFrame([applicant])
    body = client.post("/predict", json=applicant).json()
    assert body["predicted_category"] == pipeline.predict(frame)[0]
    expected = dict(zip(pipeline.classes_, pipeline.predict_proba(frame)[0]))
    assert body["probabilities"] == pytest.approx(expected)
    assert client.post("/predict", json=applicant).json() == body


@pytest.mark.parametrize("field,value", [
    ("age", 17), ("age", 81), ("age", 30.5), ("age", True), ("age", "35"),
    ("weight", -1), ("weight", 0), ("weight", 201), ("weight", "72"),
    ("height", 0), ("height", 2.2), ("height", "NaN"), ("height", True),
    ("income_lpa", -1), ("income_lpa", 151), ("income_lpa", "Infinity"),
    ("smoker", "yes"), ("smoker", 1), ("smoker", None),
    ("city", "   "), ("city", "x" * 101), ("occupation", "astronaut"),
])
def test_invalid_values(client, applicant, field, value):
    applicant[field] = value
    assert client.post("/predict", json=applicant).status_code == 422


@pytest.mark.parametrize("field", ["age", "weight", "height", "income_lpa", "smoker", "city", "occupation"])
def test_missing_values(client, applicant, field):
    del applicant[field]
    assert client.post("/predict", json=applicant).status_code == 422


def test_extra_and_malformed(client, applicant):
    assert client.post("/predict", json={**applicant, "premium_category": "Low"}).status_code == 422
    assert client.post("/predict", content="{bad", headers={"Content-Type": "application/json"}).status_code == 422


def test_unseen_city(client, applicant):
    assert client.post("/predict", json={**applicant, "city": "Unlisted Demo City"}).status_code == 200


def test_absent_model(tmp_path, applicant):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 503
        assert not client.get("/health").json()["model_loaded"]
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json=applicant).status_code == 503


def test_corrupted_model(tmp_path, applicant):
    metadata = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "pipeline.joblib").write_bytes(b"not a model")
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=applicant).status_code == 503


def test_prediction_failure_is_safe(client, applicant):
    with patch.object(client.app.state.pipeline, "predict_proba", side_effect=RuntimeError("private internals")):
        response = client.post("/predict", json=applicant)
    assert response.status_code == 500
    assert "private internals" not in response.text
