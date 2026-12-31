import sys
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.metrics import f1_score

from src.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.s3_estimator import Proj1Estimator
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_object, read_yaml_file


@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    best_model_f1_score: Optional[float]   # None if S3 has no model yet
    is_model_accepted: bool
    difference: float


class ModelEvaluation:
    def __init__(self, model_eval_config: ModelEvaluationConfig,
                 data_ingestion_artifact: DataIngestionArtifact,
                 model_trainer_artifact: ModelTrainerArtifact):
        try:
            self.model_eval_config = model_eval_config                 # bucket, key, 0.02 margin
            self.data_ingestion_artifact = data_ingestion_artifact     # where test.csv is
            self.model_trainer_artifact = model_trainer_artifact       # where the new model.pkl is
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys) from e

    def get_best_model(self) -> Optional[Proj1Estimator]:
        """The current production model in S3, or None on the very first run."""
        try:
            estimator = Proj1Estimator(bucket_name=self.model_eval_config.bucket_name,
                                       model_path=self.model_eval_config.s3_model_key_path)
            if estimator.is_model_present(model_path=self.model_eval_config.s3_model_key_path):
                logging.info("Production model found in S3")
                return estimator
            logging.info("No production model in S3 yet (first run)")
            return None
        except Exception as e:
            raise MyException(e, sys) from e

    # ----- same custom steps as data transformation (raw test.csv needs them before predicting) -----
    def _map_gender_column(self, df: pd.DataFrame) -> pd.DataFrame:
        df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1}).astype(int)
        return df

    def _drop_id_column(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in self._schema_config["drop_columns"] if c in df.columns]
        return df.drop(columns=drop_cols)

    def _create_dummy_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(df, drop_first=True)

    def _rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns={
            "Vehicle_Age_< 1 Year": "Vehicle_Age_lt_1_Year",
            "Vehicle_Age_> 2 Years": "Vehicle_Age_gt_2_Years",
        })
        for col in ["Vehicle_Age_lt_1_Year", "Vehicle_Age_gt_2_Years", "Vehicle_Damage_Yes"]:
            if col in df.columns:
                df[col] = df[col].astype("int")
        return df
    # shortcut: these steps are copied from DataTransformation; move them into one shared module if they ever change

    def evaluate_model(self) -> EvaluateModelResponse:
        try:
            # 1. raw test data → same preparation as training
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            x, y = test_df.drop(columns=[TARGET_COLUMN]), test_df[TARGET_COLUMN]
            x = self._map_gender_column(x)
            x = self._drop_id_column(x)
            x = self._create_dummy_columns(x)
            x = self._rename_columns(x)
            logging.info(f"Prepared raw test data: {x.shape}")

            # 2. NEW model: score it on THIS data (not the trainer's number)
            trained_model = load_object(self.model_trainer_artifact.trained_model_file_path)
            x = x.reindex(columns=trained_model.preprocessing_object.feature_names_in_, fill_value=0)
            trained_model_f1_score = f1_score(y, trained_model.predict(x))
            logging.info(f"New model F1 on raw test.csv: {trained_model_f1_score:.4f} "
                         f"(trainer reported {self.model_trainer_artifact.metric_artifact.f1_score:.4f})")

            # 3. OLD model from S3 (if any): score it on the SAME data
            best_model_f1_score = None
            best_model = self.get_best_model()
            if best_model is not None:
                best_model_f1_score = f1_score(y, best_model.predict(x))
                logging.info(f"Production (S3) model F1 on raw test.csv: {best_model_f1_score:.4f}")

            # 4. decide: first run → accept; else must beat old by the margin
            threshold = self.model_eval_config.changed_threshold_score
            old_score = 0.0 if best_model_f1_score is None else best_model_f1_score
            is_accepted = best_model_f1_score is None or trained_model_f1_score > best_model_f1_score + threshold
            difference = trained_model_f1_score - old_score
            logging.info(f"Accepted: {is_accepted} | difference: {difference:.4f} | required margin: {threshold}")

            return EvaluateModelResponse(trained_model_f1_score=trained_model_f1_score,
                                         best_model_f1_score=best_model_f1_score,
                                         is_model_accepted=is_accepted,
                                         difference=difference)
        except Exception as e:
            raise MyException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        logging.info("Entered initiate_model_evaluation method of ModelEvaluation class")
        try:
            result = self.evaluate_model()
            artifact = ModelEvaluationArtifact(
                is_model_accepted=result.is_model_accepted,
                changed_f1=result.difference,
                s3_model_path=self.model_eval_config.s3_model_key_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
            )
            logging.info(f"Model evaluation artifact: {artifact}")
            logging.info("Exited initiate_model_evaluation method of ModelEvaluation class")
            return artifact
        except Exception as e:
            raise MyException(e, sys) from e