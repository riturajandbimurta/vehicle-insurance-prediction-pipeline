import os
from dataclasses import dataclass
from datetime import datetime

from src.constants import (
    ARTIFACT_DIR,
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DIR_NAME,
    DATA_INGESTION_FEATURE_STORE_DIR,
    DATA_INGESTION_INGESTED_DIR,
    DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO,
    DATA_TRANSFORMATION_DIR_NAME,
    DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
    DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
    DATA_VALIDATION_DIR_NAME,
    DATA_VALIDATION_REPORT_FILE_NAME,
    FILE_NAME,
    MODEL_BUCKET_NAME,
    MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE,
    MODEL_FILE_NAME,
    MODEL_TRAINER_CRITERION,
    MODEL_TRAINER_DIR_NAME,
    MODEL_TRAINER_EXPECTED_SCORE,
    MODEL_TRAINER_MAX_DEPTH,
    MODEL_TRAINER_MIN_SAMPLES_LEAF,
    MODEL_TRAINER_MIN_SAMPLES_SPLIT,
    MODEL_TRAINER_N_ESTIMATORS,
    MODEL_TRAINER_RANDOM_STATE,
    MODEL_TRAINER_TRAINED_MODEL_DIR,
    PIPELINE_NAME,
    PREPROCESSING_OBJECT_FILE_NAME,
    TEST_FILE_NAME,
    TRAIN_FILE_NAME,
)

TIMESTAMP: str = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: str = os.path.join(ARTIFACT_DIR, TIMESTAMP)
    timestamp: str = TIMESTAMP


training_pipeline_config: TrainingPipelineConfig = TrainingPipelineConfig()


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME)
    feature_store_file_path: str = os.path.join(data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, FILE_NAME)
    training_file_path: str = os.path.join(data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TRAIN_FILE_NAME)
    testing_file_path: str = os.path.join(data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TEST_FILE_NAME)
    train_test_split_ratio: float = DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
    collection_name: str = DATA_INGESTION_COLLECTION_NAME


@dataclass
class DataValidationConfig:
    data_validation_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_VALIDATION_DIR_NAME)
    validation_report_file_path: str = os.path.join(data_validation_dir, DATA_VALIDATION_REPORT_FILE_NAME)


@dataclass
class DataTransformationConfig:
    data_transformation_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME)
    transformed_train_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, TRAIN_FILE_NAME.replace("csv", "npy"))
    transformed_test_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, TEST_FILE_NAME.replace("csv", "npy"))
    transformed_object_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR, PREPROCESSING_OBJECT_FILE_NAME)


@dataclass
class ModelTrainerConfig:
    model_trainer_dir: str = os.path.join(training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME)
    trained_model_file_path: str = os.path.join(model_trainer_dir, MODEL_TRAINER_TRAINED_MODEL_DIR, MODEL_FILE_NAME)
    expected_score: float = MODEL_TRAINER_EXPECTED_SCORE
    _n_estimators: int = MODEL_TRAINER_N_ESTIMATORS
    _min_samples_split: int = MODEL_TRAINER_MIN_SAMPLES_SPLIT
    _min_samples_leaf: int = MODEL_TRAINER_MIN_SAMPLES_LEAF
    _max_depth: int = MODEL_TRAINER_MAX_DEPTH
    _criterion: str = MODEL_TRAINER_CRITERION
    _random_state: int = MODEL_TRAINER_RANDOM_STATE


@dataclass
class ModelEvaluationConfig:
    changed_threshold_score: float = MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE   # 0.02
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_FILE_NAME                                    # "model.pkl" inside the bucket


@dataclass
class ModelPusherConfig:
    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_FILE_NAME
    


@dataclass
class VehiclePredictorConfig:
    model_file_path: str = MODEL_FILE_NAME        # "model.pkl" in the bucket
    model_bucket_name: str = MODEL_BUCKET_NAME