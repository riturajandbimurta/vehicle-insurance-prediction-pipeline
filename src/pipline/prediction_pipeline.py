import sys

from pandas import DataFrame

from src.entity.config_entity import VehiclePredictorConfig
from src.entity.s3_estimator import Proj1Estimator
from src.exception import MyException
from src.logger import logging


class VehicleData:
    """Holds the 11 inputs from the form and turns them into a 1-row DataFrame."""

    def __init__(self, Gender, Age, Driving_License, Region_Code, Previously_Insured,
                 Annual_Premium, Policy_Sales_Channel, Vintage,
                 Vehicle_Age_lt_1_Year, Vehicle_Age_gt_2_Years, Vehicle_Damage_Yes):
        self.Gender = Gender
        self.Age = Age
        self.Driving_License = Driving_License
        self.Region_Code = Region_Code
        self.Previously_Insured = Previously_Insured
        self.Annual_Premium = Annual_Premium
        self.Policy_Sales_Channel = Policy_Sales_Channel
        self.Vintage = Vintage
        self.Vehicle_Age_lt_1_Year = Vehicle_Age_lt_1_Year
        self.Vehicle_Age_gt_2_Years = Vehicle_Age_gt_2_Years
        self.Vehicle_Damage_Yes = Vehicle_Damage_Yes

    def get_vehicle_data_as_dict(self) -> dict:
        # each value in a list = one row; same column names as in training
        return {
            "Gender": [self.Gender],
            "Age": [self.Age],
            "Driving_License": [self.Driving_License],
            "Region_Code": [self.Region_Code],
            "Previously_Insured": [self.Previously_Insured],
            "Annual_Premium": [self.Annual_Premium],
            "Policy_Sales_Channel": [self.Policy_Sales_Channel],
            "Vintage": [self.Vintage],
            "Vehicle_Age_lt_1_Year": [self.Vehicle_Age_lt_1_Year],
            "Vehicle_Age_gt_2_Years": [self.Vehicle_Age_gt_2_Years],
            "Vehicle_Damage_Yes": [self.Vehicle_Damage_Yes],
        }

    def get_vehicle_input_data_frame(self) -> DataFrame:
        try:
            df = DataFrame(self.get_vehicle_data_as_dict())
            logging.info(f"Built input DataFrame with columns {list(df.columns)}")
            return df
        except Exception as e:
            raise MyException(e, sys) from e


class VehicleDataClassifier:
    """Keeps ONE Proj1Estimator, so the model is downloaded once and reused for every request."""

    def __init__(self, prediction_pipeline_config: VehiclePredictorConfig = VehiclePredictorConfig()):
        self.config = prediction_pipeline_config
        self.estimator = Proj1Estimator(bucket_name=self.config.model_bucket_name,
                                        model_path=self.config.model_file_path)

    def load(self) -> None:
        """Download the model now (called once when the app starts)."""
        try:
            self.estimator.loaded_model = self.estimator.load_model()
            logging.info("Model loaded into memory, ready for predictions")
        except Exception as e:
            raise MyException(e, sys) from e

    def predict(self, dataframe: DataFrame):
        try:
            return self.estimator.predict(dataframe)   # reuses the loaded model
        except Exception as e:
            raise MyException(e, sys) from e