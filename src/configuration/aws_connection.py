import os
import sys

import boto3
from dotenv import load_dotenv

from src.constants import AWS_ACCESS_KEY_ID_ENV_KEY, AWS_SECRET_ACCESS_KEY_ENV_KEY, REGION_NAME
from src.exception import MyException
from src.logger import logging

load_dotenv()   # reads the AWS keys from .env


class S3Client:
    s3_client = None     # shared by all objects → connect only once (like MongoDBClient)
    s3_resource = None

    def __init__(self, region_name: str = REGION_NAME):
        try:
            if S3Client.s3_resource is None or S3Client.s3_client is None:
                access_key_id = os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY)
                secret_access_key = os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY)
                if access_key_id is None:
                    raise Exception(f"Environment variable '{AWS_ACCESS_KEY_ID_ENV_KEY}' is not set.")
                if secret_access_key is None:
                    raise Exception(f"Environment variable '{AWS_SECRET_ACCESS_KEY_ENV_KEY}' is not set.")

                S3Client.s3_resource = boto3.resource(
                    "s3", aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key, region_name=region_name)
                S3Client.s3_client = boto3.client(
                    "s3", aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key, region_name=region_name)
                logging.info(f"Created S3 connection in region {region_name}")

            self.s3_resource = S3Client.s3_resource
            self.s3_client = S3Client.s3_client
        except Exception as e:
            raise MyException(e, sys) from e