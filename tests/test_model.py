import glob

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

from src.entity.estimator import MyModel
from src.pipline.prediction_pipeline import VehicleData
from src.utils.main_utils import load_object

# Test 2 from the app: Gender, Age, DL, Region, Prev_Insured, Premium, Channel, Vintage, 3 dummies
SAMPLE = [1, 45, 1, 50, 1, 33000, 26, 31, 0, 0, 0]


def test_vehicle_data_makes_one_row_with_11_columns():
    df = VehicleData(*SAMPLE).get_vehicle_input_data_frame()
    assert df.shape == (1, 11)
    assert df["Age"].iloc[0] == 45


def test_mymodel_predict_returns_model_answer():
    df = VehicleData(*SAMPLE).get_vehicle_input_data_frame()
    # tiny fake preprocessor + model, so no S3 / no real model.pkl needed
    scaler = StandardScaler().fit(pd.concat([df, df + 1]))
    clf = DummyClassifier(strategy="constant", constant=1).fit(scaler.transform(df), [1])
    preds = MyModel(scaler, clf).predict(df)
    assert list(preds) == [1]      # dummy always says 1 → MyModel must return exactly that


def test_real_trained_model_if_available():
    # local only: artifact/ is gitignored, so CI skips this
    paths = sorted(glob.glob("artifact/**/model.pkl", recursive=True))
    if not paths:
        pytest.skip("no trained model in artifact/ (normal in CI)")
    model = load_object(paths[-1])                      # newest run's MyModel
    df = VehicleData(*SAMPLE).get_vehicle_input_data_frame()
    assert model.predict(df)[0] in (0, 1)