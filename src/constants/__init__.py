import os

# ---- MongoDB ----
DATABASE_NAME = "Proj1"
COLLECTION_NAME = "Proj1-Data"
MONGODB_URL_KEY = "MONGODB_URL"   # name of the variable in .env, not the URL itself

# ---- pipeline / artifacts ----
PIPELINE_NAME: str = ""
ARTIFACT_DIR: str = "artifact"

# ---- data ----
TARGET_COLUMN = "Response"
FILE_NAME: str = "data.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")

# ---- data ingestion ----
DATA_INGESTION_COLLECTION_NAME: str = "Proj1-Data"
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.25


# ---- data validation ----
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.yaml"


# ---- data transformation ----
PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"


# ---- model trainer ----
MODEL_FILE_NAME: str = "model.pkl"
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.40   # minimum TEST F1; provisional, we set it properly after the first honest run
MODEL_TRAINER_N_ESTIMATORS: int = 200
MODEL_TRAINER_MIN_SAMPLES_SPLIT: int = 7
MODEL_TRAINER_MIN_SAMPLES_LEAF: int = 6
MODEL_TRAINER_MAX_DEPTH: int = 10
MODEL_TRAINER_CRITERION: str = "entropy"
MODEL_TRAINER_RANDOM_STATE: int = 101


# ---- AWS ----
AWS_ACCESS_KEY_ID_ENV_KEY = "AWS_ACCESS_KEY_ID"          # names of the .env variables, not the secrets
AWS_SECRET_ACCESS_KEY_ENV_KEY = "AWS_SECRET_ACCESS_KEY"
REGION_NAME = "us-east-1"


# ---- model evaluation / pusher ----
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.02
MODEL_BUCKET_NAME: str = "bimurta-vehicle-insurance-models"


# ---- app ----
APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")   # Mac: 127.0.0.1 | Docker sets APP_HOST=0.0.0.0
APP_PORT: int = 8000          # 5000 is taken by macOS AirPlay Receiver