import sys
from typing import Optional

import numpy as np
import pandas as pd

from src.configuration.mongo_db_connection import MongoDBClient
from src.constants import DATABASE_NAME
from src.exception import MyException
from src.logger import logging


class Proj1Data:
    def __init__(self) -> None:
        try:
            self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)
        except Exception as e:
            raise MyException(e, sys) from e

    def export_collection_as_dataframe(
        self, collection_name: str, database_name: Optional[str] = None
    ) -> pd.DataFrame:
        try:
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
            else:
                collection = self.mongo_client.client[database_name][collection_name]

            logging.info("Fetching data from MongoDB...")
            df = pd.DataFrame(list(collection.find({}, {"_id": 0})))
            logging.info(f"Data fetched with len: {len(df)}")

            if "id" in df.columns:
                df = df.drop(columns=["id"])
            df.replace({"na": np.nan}, inplace=True)
            return df
        except Exception as e:
            raise MyException(e, sys) from e