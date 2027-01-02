from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module


class FakeClassifier:
    """Stands in for VehicleDataClassifier: no S3, always predicts 0 (Response-No)."""

    def __init__(self):
        self.estimator = SimpleNamespace(loaded_model=None)   # same shape /health reads

    def load(self):
        self.estimator.loaded_model = "fake-model"

    def predict(self, dataframe):
        return [0]


@pytest.fixture
def client(monkeypatch):
    # swap the real class for the fake BEFORE the app starts
    monkeypatch.setattr(app_module, "VehicleDataClassifier", FakeClassifier)
    with TestClient(app_module.app) as c:   # 'with' runs lifespan → uses FakeClassifier
        yield c


VALID = {
    "Gender": 1, "Age": 45, "Driving_License": 1, "Region_Code": 50,
    "Previously_Insured": 1, "Annual_Premium": 33000, "Policy_Sales_Channel": 26,
    "Vintage": 31, "Vehicle_Age_lt_1_Year": 0, "Vehicle_Age_gt_2_Years": 0,
    "Vehicle_Damage_Yes": 0,
}


def test_health_says_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_valid_form_shows_prediction(client):
    r = client.post("/", data=VALID)
    assert r.status_code == 200
    assert "Response-No" in r.text


def test_form_rejects_age_below_18(client):
    r = client.post("/", data={**VALID, "Age": 10})
    assert r.status_code == 422      # FastAPI's "invalid input" code