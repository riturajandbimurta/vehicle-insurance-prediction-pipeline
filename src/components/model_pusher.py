import sys

from src.entity.artifact_entity import ModelEvaluationArtifact, ModelPusherArtifact
from src.entity.config_entity import ModelPusherConfig
from src.entity.s3_estimator import Proj1Estimator
from src.exception import MyException
from src.logger import logging


class ModelPusher:
    def __init__(self, model_evaluation_artifact: ModelEvaluationArtifact,
                 model_pusher_config: ModelPusherConfig):
        self.model_evaluation_artifact = model_evaluation_artifact   # which local model.pkl to upload
        self.model_pusher_config = model_pusher_config               # which bucket + key
        self.proj1_estimator = Proj1Estimator(bucket_name=model_pusher_config.bucket_name,
                                              model_path=model_pusher_config.s3_model_key_path)

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        logging.info("Entered initiate_model_pusher method of ModelPusher class")
        try:
            logging.info("Uploading accepted model to S3")
            self.proj1_estimator.save_model(from_file=self.model_evaluation_artifact.trained_model_path)

            artifact = ModelPusherArtifact(bucket_name=self.model_pusher_config.bucket_name,
                                           s3_model_path=self.model_pusher_config.s3_model_key_path)
            logging.info(f"Model pusher artifact: {artifact}")
            logging.info("Exited initiate_model_pusher method of ModelPusher class")
            return artifact
        except Exception as e:
            raise MyException(e, sys) from e