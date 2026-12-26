# from src.logger import logging

# logging.debug("debug test")
# logging.info("info test")

# import sys

# from src.exception import MyException


# try:
#     a = 1 / 0
# except Exception as e:
#     logging.info("about to raise custom exception")
#     raise MyException(e, sys) from e

from src.pipline.training_pipeline import TrainPipeline

pipeline = TrainPipeline()
pipeline.run_pipeline()