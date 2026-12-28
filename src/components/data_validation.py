import sys

import pandas as pd
from pandas import DataFrame
from pandas.api.types import is_float_dtype, is_integer_dtype, is_object_dtype, is_string_dtype

from src.constants import SCHEMA_FILE_PATH
from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.entity.config_entity import DataValidationConfig
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import read_yaml_file, write_yaml_file

# Our addition: schema type word → pandas check
TYPE_CHECKS = {
    "int": is_integer_dtype,
    "float": is_float_dtype,
    "category": lambda col: is_object_dtype(col) or is_string_dtype(col),
}


class DataValidation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact,
                 data_validation_config: DataValidationConfig):
        """
        data_ingestion_artifact: tells us where train.csv / test.csv are
        data_validation_config: tells us where to save report.yaml
        """
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
            # [{'Gender': 'category'}, {'Age': 'int'}, ...] → {'Gender': 'category', 'Age': 'int', ...}
            self._expected = {name: kind for col in self._schema_config["columns"]
                              for name, kind in col.items()}
            logging.info(f"Loaded schema from {SCHEMA_FILE_PATH} with {len(self._expected)} columns")
        except Exception as e:
            raise MyException(e, sys) from e

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        """ check: same number of columns as the schema.
         if it fails, log exactly WHICH columns are missing or extra."""
        try:
            status = len(dataframe.columns) == len(self._expected)
            logging.info(f"Column count | data: {len(dataframe.columns)} | schema: {len(self._expected)} | match: [{status}]")

            missing = [c for c in self._expected if c not in dataframe.columns]
            extra = [c for c in dataframe.columns if c not in self._expected]
            if missing:
                logging.info(f"Columns in schema but not in data: {missing}")
            if extra:
                logging.info(f"Columns in data but not in schema: {extra}")

            # count alone can pass by luck (e.g. 'id' swapped for '_id'), so names must match too
            return status and not missing and not extra
        except Exception as e:
            raise MyException(e, sys) from e

    def is_column_exist(self, df: DataFrame) -> bool:
        """check: every numerical and categorical column from the schema exists in the data."""
        try:
            dataframe_columns = df.columns
            missing_numerical_columns = [c for c in self._schema_config["numerical_columns"]
                                         if c not in dataframe_columns]
            missing_categorical_columns = [c for c in self._schema_config["categorical_columns"]
                                           if c not in dataframe_columns]

            if missing_numerical_columns:
                logging.info(f"Missing numerical columns: {missing_numerical_columns}")
            if missing_categorical_columns:
                logging.info(f"Missing categorical columns: {missing_categorical_columns}")

            status = not missing_numerical_columns and not missing_categorical_columns
            logging.info(f"All numerical/categorical columns present: [{status}]")
            return status
        except Exception as e:
            raise MyException(e, sys) from e

    def validate_dtypes(self, df: DataFrame) -> bool:
        """ schema lists types and checks them."""
        try:
            wrong = [f"{c} (expected {kind}, got {df[c].dtype})"
                     for c, kind in self._expected.items()
                     if c in df.columns and not TYPE_CHECKS[kind](df[c])]
            if wrong:
                logging.info(f"Columns with wrong dtype: {wrong}")
            status = not wrong
            logging.info(f"All column dtypes match schema: [{status}]")
            return status
        except Exception as e:
            raise MyException(e, sys) from e

    @staticmethod
    def read_data(file_path: str) -> DataFrame:
        try:
            df = pd.read_csv(file_path)
            logging.info(f"Read {file_path} with shape {df.shape}")
            return df
        except Exception as e:
            raise MyException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        logging.info("Entered initiate_data_validation method of DataValidation class")
        try:
            validation_error_msg = ""

            train_df = DataValidation.read_data(file_path=self.data_ingestion_artifact.trained_file_path)
            test_df = DataValidation.read_data(file_path=self.data_ingestion_artifact.test_file_path)

            # 1. column count (+ names) — train / test
            logging.info("Check 1/3: number of columns")
            if not self.validate_number_of_columns(dataframe=train_df):
                validation_error_msg += "Columns are missing or extra in training dataframe. "
            if not self.validate_number_of_columns(dataframe=test_df):
                validation_error_msg += "Columns are missing or extra in test dataframe. "

            # 2. numerical / categorical columns exist — train / test
            logging.info("Check 2/3: numerical and categorical columns exist")
            if not self.is_column_exist(df=train_df):
                validation_error_msg += "Numerical/categorical columns missing in training dataframe. "
            if not self.is_column_exist(df=test_df):
                validation_error_msg += "Numerical/categorical columns missing in test dataframe. "

            # 3. dtypes — train / test (our addition)
            logging.info("Check 3/3: column dtypes")
            if not self.validate_dtypes(df=train_df):
                validation_error_msg += "Wrong dtypes in training dataframe. "
            if not self.validate_dtypes(df=test_df):
                validation_error_msg += "Wrong dtypes in test dataframe. "

            # no complaints collected → passed
            validation_status = len(validation_error_msg) == 0
            logging.info(f"Validation status: [{validation_status}]")
            if not validation_status:
                logging.info(f"Validation problems: {validation_error_msg.strip()}")

            report_path = self.data_validation_config.validation_report_file_path
            write_yaml_file(file_path=report_path,
                            content={"validation_status": validation_status,
                                     "message": validation_error_msg.strip()})
            logging.info(f"Validation report saved to {report_path}")

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                message=validation_error_msg.strip(),
                validation_report_file_path=report_path,
            )
            logging.info(f"Data validation artifact: {data_validation_artifact}")
            logging.info("Exited initiate_data_validation method of DataValidation class")
            return data_validation_artifact
        except Exception as e:
            raise MyException(e, sys) from e