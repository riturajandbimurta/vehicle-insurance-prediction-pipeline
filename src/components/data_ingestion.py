import os
import sys

from pandas import DataFrame
from sklearn.model_selection import train_test_split

from src.constants import TARGET_COLUMN
from src.data_access.proj1_data import Proj1Data
from src.entity.artifact_entity import DataIngestionArtifact
from src.entity.config_entity import DataIngestionConfig
from src.exception import MyException
from src.logger import logging


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig = DataIngestionConfig()):
        self.data_ingestion_config = data_ingestion_config

    def export_data_into_feature_store(self) -> DataFrame:
        logging.info("Entered export_data_into_feature_store method of DataIngestion class")
        try:
            logging.info("Exporting data from MongoDB")
            dataframe = Proj1Data().export_collection_as_dataframe(
                collection_name=self.data_ingestion_config.collection_name
            )
            logging.info(f"Shape of dataframe: {dataframe.shape}")

            path = self.data_ingestion_config.feature_store_file_path
            os.makedirs(os.path.dirname(path), exist_ok=True)
            logging.info(f"Saving exported data into feature store file path: {path}")
            dataframe.to_csv(path, index=False, header=True)

            logging.info("Exited export_data_into_feature_store method of DataIngestion class")
            return dataframe
        except Exception as e:
            raise MyException(e, sys) from e

    def split_data_as_train_test(self, dataframe: DataFrame) -> None:
        logging.info("Entered split_data_as_train_test method of DataIngestion class")
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42,
                stratify=dataframe[TARGET_COLUMN],
            )
            logging.info("Performed train test split on the dataframe")
            logging.info(
                f"Response ratio | train: {train_set[TARGET_COLUMN].mean():.4f} "
                f"| test: {test_set[TARGET_COLUMN].mean():.4f}"
            )

            train_path = self.data_ingestion_config.training_file_path
            test_path = self.data_ingestion_config.testing_file_path
            os.makedirs(os.path.dirname(train_path), exist_ok=True)

            logging.info("Exporting train and test file path")
            train_set.to_csv(train_path, index=False, header=True)
            test_set.to_csv(test_path, index=False, header=True)
            logging.info(f"Train {train_set.shape} and test {test_set.shape} saved")

            logging.info("Exited split_data_as_train_test method of DataIngestion class")
        except Exception as e:
            raise MyException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        logging.info("Entered initiate_data_ingestion method of DataIngestion class")
        try:
            dataframe = self.export_data_into_feature_store()
            logging.info("Got the data from MongoDB")

            self.split_data_as_train_test(dataframe)
            logging.info("Performed train test split on the dataset")

            artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )
            logging.info(f"Data ingestion artifact: {artifact}")
            logging.info("Exited initiate_data_ingestion method of DataIngestion class")
            return artifact
        except Exception as e:
            raise MyException(e, sys) from e