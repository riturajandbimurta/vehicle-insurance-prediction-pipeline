import sys

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from src.entity.config_entity import DataTransformationConfig
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import read_yaml_file, save_numpy_array_data, save_object


class DataTransformation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact,
                 data_transformation_config: DataTransformationConfig,
                 data_validation_artifact: DataValidationArtifact):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact          # where train/test are
            self.data_transformation_config = data_transformation_config    # where to save outputs
            self.data_validation_artifact = data_validation_artifact        # did validation pass?
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys) from e

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise MyException(e, sys) from e

    def get_data_transformer_object(self) -> Pipeline:
        """Builds (does NOT run) the scaling pipeline."""
        logging.info("Entered get_data_transformer_object method of DataTransformation class")
        try:
            num_features = self._schema_config["num_features"]   # Age, Vintage → StandardScaler
            mm_columns = self._schema_config["mm_columns"]       # Annual_Premium → MinMaxScaler
            logging.info(f"StandardScaler cols: {num_features} | MinMaxScaler cols: {mm_columns}")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("StandardScaler", StandardScaler(), num_features),
                    ("MinMaxScaler", MinMaxScaler(), mm_columns),
                ],
                remainder="passthrough",   # every other column stays as it is
            )
            final_pipeline = Pipeline(steps=[("Preprocessor", preprocessor)])
            logging.info("Exited get_data_transformer_object method of DataTransformation class")
            return final_pipeline
        except Exception as e:
            raise MyException(e, sys) from e

    # ---------- small custom steps (same as the video) ----------
    def _map_gender_column(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Mapping 'Gender' column: Female → 0, Male → 1")
        df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1}).astype(int)
        return df

    def _drop_id_column(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in self._schema_config["drop_columns"] if c in df.columns]
        logging.info(f"Dropping columns (if present): {drop_cols}")
        return df.drop(columns=drop_cols)

    def _create_dummy_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Creating dummy columns for categorical features")
        return pd.get_dummies(df, drop_first=True)

    def _rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Renaming dummy columns and casting them to int")
        df = df.rename(columns={
            "Vehicle_Age_< 1 Year": "Vehicle_Age_lt_1_Year",
            "Vehicle_Age_> 2 Years": "Vehicle_Age_gt_2_Years",
        })
        for col in ["Vehicle_Age_lt_1_Year", "Vehicle_Age_gt_2_Years", "Vehicle_Damage_Yes"]:
            if col in df.columns:
                df[col] = df[col].astype("int")
        return df

    def _custom_steps(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._map_gender_column(df)
        df = self._drop_id_column(df)
        df = self._create_dummy_columns(df)
        df = self._rename_columns(df)
        return df

    # ---------- main method ----------
    def initiate_data_transformation(self) -> DataTransformationArtifact:
        logging.info("Entered initiate_data_transformation method of DataTransformation class")
        try:
            # 0. gate: no point transforming bad data
            if not self.data_validation_artifact.validation_status:
                raise Exception(self.data_validation_artifact.message)
            logging.info("Validation passed, starting transformation")

            # 1. load
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)
            logging.info(f"Loaded train {train_df.shape} and test {test_df.shape}")

            # 2. split features / target
            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN])
            target_feature_train_df = train_df[TARGET_COLUMN]
            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN])
            target_feature_test_df = test_df[TARGET_COLUMN]
            logging.info("Separated input features and target for train and test")

            # 3. custom steps (gender map, drop, dummies, rename)
            input_feature_train_df = self._custom_steps(input_feature_train_df)
            input_feature_test_df = self._custom_steps(input_feature_test_df)
            # fix: make test have exactly train's columns (a missing category would break the model)
            input_feature_test_df = input_feature_test_df.reindex(
                columns=input_feature_train_df.columns, fill_value=0)
            logging.info(f"Features after custom steps: {list(input_feature_train_df.columns)}")

            # 4. scale: FIT on train only, just TRANSFORM test
            preprocessor = self.get_data_transformer_object()
            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)
            logging.info("Scaling done: fit on train, transform on test")

            # 5. SMOTEENN on TRAIN ONLY (the video also resampled test → inflated scores)
            logging.info(f"Train class balance before SMOTEENN: {target_feature_train_df.value_counts().to_dict()}")
            smt = SMOTEENN(sampling_strategy="minority", random_state=42)
            input_feature_train_final, target_feature_train_final = smt.fit_resample(
                input_feature_train_arr, target_feature_train_df)
            logging.info(f"Train class balance after SMOTEENN: {pd.Series(target_feature_train_final).value_counts().to_dict()}")
            logging.info("Test set left untouched, so it still looks like real data")

            # 6. join features + target back into one array each
            train_arr = np.c_[input_feature_train_final, np.array(target_feature_train_final)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]
            logging.info(f"Final arrays | train {train_arr.shape} | test {test_arr.shape}")

            # 7. save
            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, array=train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, array=test_arr)
            logging.info("Saved preprocessing.pkl, train.npy and test.npy")

            artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )
            logging.info(f"Data transformation artifact: {artifact}")
            logging.info("Exited initiate_data_transformation method of DataTransformation class")
            return artifact
        except Exception as e:
            raise MyException(e, sys) from e