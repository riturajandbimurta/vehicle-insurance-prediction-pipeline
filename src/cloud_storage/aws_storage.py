import sys

import dill
from botocore.exceptions import ClientError

from src.configuration.aws_connection import S3Client
from src.exception import MyException
from src.logger import logging


class SimpleStorageService:
    """General S3 file helpers: check, read, download a model, upload."""

    def __init__(self):
        s3 = S3Client()                     # reuses the one shared connection
        self.s3_resource = s3.s3_resource
        self.s3_client = s3.s3_client

    def s3_key_path_available(self, bucket_name: str, s3_key: str) -> bool:
        """True if this EXACT file exists in the bucket."""
        try:
            self.s3_client.head_object(Bucket=bucket_name, Key=s3_key)
            logging.info(f"Found s3://{bucket_name}/{s3_key}")
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
                logging.info(f"Not found: s3://{bucket_name}/{s3_key}")
                return False
            raise MyException(e, sys) from e    # access/network problems must STOP the pipeline

    def get_bucket(self, bucket_name: str):
        try:
            return self.s3_resource.Bucket(bucket_name)
        except Exception as e:
            raise MyException(e, sys) from e

    def read_object_bytes(self, bucket_name: str, s3_key: str) -> bytes:
        """Download a file's raw bytes into memory."""
        try:
            obj = self.s3_resource.Object(bucket_name, s3_key)
            return obj.get()["Body"].read()
        except Exception as e:
            raise MyException(e, sys) from e

    def load_model(self, model_name: str, bucket_name: str, model_dir: str = None) -> object:
        """Download a saved model from S3 and turn it back into a Python object."""
        try:
            s3_key = f"{model_dir}/{model_name}" if model_dir else model_name
            model_bytes = self.read_object_bytes(bucket_name, s3_key)
            model = dill.loads(model_bytes)     # same library save_object used
            logging.info(f"Loaded production model from s3://{bucket_name}/{s3_key}")
            return model
        except Exception as e:
            raise MyException(e, sys) from e

    def upload_file(self, from_filename: str, to_filename: str, bucket_name: str) -> None:
        """Upload a local file to S3 (the local file is kept)."""
        try:
            logging.info(f"Uploading {from_filename} → s3://{bucket_name}/{to_filename}")
            self.s3_client.upload_file(from_filename, bucket_name, to_filename)
            logging.info("Upload finished")
        except Exception as e:
            raise MyException(e, sys) from e