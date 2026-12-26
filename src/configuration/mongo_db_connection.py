import os
import sys

import certifi
import pymongo
from dotenv import load_dotenv

from src.constants import DATABASE_NAME, MONGODB_URL_KEY
from src.exception import MyException
from src.logger import logging

load_dotenv()            # reads .env → no need for `export` in the terminal
ca = certifi.where()     # trusted certificates for the secure connection


class MongoDBClient:
    client = None        # shared by all objects → connect only once

    def __init__(self, database_name: str = DATABASE_NAME) -> None:
        try:
            if MongoDBClient.client is None:
                mongo_db_url = os.getenv(MONGODB_URL_KEY)
                if mongo_db_url is None:
                    raise Exception(f"Environment variable '{MONGODB_URL_KEY}' is not set.")
                MongoDBClient.client = pymongo.MongoClient(mongo_db_url, tlsCAFile=ca)

            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name
            logging.info("MongoDB connection successful.")
        except Exception as e:
            raise MyException(e, sys) from e