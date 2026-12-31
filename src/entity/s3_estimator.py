import sys

from pandas import DataFrame

from src.cloud_storage.aws_storage import SimpleStorageService
from src.entity.estimator import MyModel
from src.exception import MyException
from src.logger import logging


class Proj1Estimator:
    """The production model stored in S3: check, load, save, predict."""

    def __init__(self, bucket_name: str, model_path: str):
        self.bucket_name = bucket_name
        self.model_path = model_path            # key inside the bucket, e.g. "model.pkl"
        self.s3 = SimpleStorageService()
        self.loaded_model: MyModel = None       # filled the first time it's needed

    def is_model_present(self, model_path: str) -> bool:
        """True/False if the model exists. Real errors (network, permission) are RAISED,
        so a broken connection can't look like 'no model yet'."""
        return self.s3.s3_key_path_available(bucket_name=self.bucket_name, s3_key=model_path)

    def load_model(self) -> MyModel:
        try:
            return self.s3.load_model(self.model_path, bucket_name=self.bucket_name)
        except Exception as e:
            raise MyException(e, sys) from e

    def save_model(self, from_file: str) -> None:
        """Upload a local model.pkl to S3 (bucket versioning keeps the old ones)."""
        try:
            self.s3.upload_file(from_file, to_filename=self.model_path, bucket_name=self.bucket_name)
            logging.info(f"Model saved to s3://{self.bucket_name}/{self.model_path}")
        except Exception as e:
            raise MyException(e, sys) from e

    def predict(self, dataframe: DataFrame):
        """Lazy loading: download the model only on the first call, then reuse it."""
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()
            return self.loaded_model.predict(dataframe=dataframe)
        except Exception as e:
            raise MyException(e, sys) from e