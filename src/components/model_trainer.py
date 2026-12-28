import sys
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from src.entity.config_entity import ModelTrainerConfig
from src.entity.estimator import MyModel
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_numpy_array_data, load_object, save_object


class ModelTrainer:
    def __init__(self, data_transformation_artifact: DataTransformationArtifact,
                 model_trainer_config: ModelTrainerConfig):
        self.data_transformation_artifact = data_transformation_artifact   # where train.npy/test.npy/preprocessing.pkl are
        self.model_trainer_config = model_trainer_config                   # where to save model.pkl + RF settings

    def get_model_object_and_report(self, train: np.ndarray, test: np.ndarray) -> Tuple[object, ClassificationMetricArtifact]:
        logging.info("Entered get_model_object_and_report method of ModelTrainer class")
        try:
            # last column = target, the rest = features
            x_train, y_train = train[:, :-1], train[:, -1]
            x_test, y_test = test[:, :-1], test[:, -1]
            logging.info(f"x_train {x_train.shape} | x_test {x_test.shape}")

            cfg = self.model_trainer_config
            model = RandomForestClassifier(
                n_estimators=cfg._n_estimators,
                min_samples_split=cfg._min_samples_split,
                min_samples_leaf=cfg._min_samples_leaf,
                max_depth=cfg._max_depth,
                criterion=cfg._criterion,
                random_state=cfg._random_state,
                n_jobs=-1,   # use all CPU cores (faster); try 2 if your Mac struggles
            )
            logging.info(f"Training RandomForestClassifier: {model.get_params()}")
            model.fit(x_train, y_train)
            logging.info("Model training done")

            # evaluate on the UNTOUCHED test set (real-world 12% positives)
            y_pred = model.predict(x_test)
            y_prob = model.predict_proba(x_test)[:, 1]

            f1 = f1_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)

            # extra metrics, logged only
            positive_rate = y_test.mean()
            baseline_f1 = 2 * positive_rate / (positive_rate + 1)   # "say yes to everyone"
            logging.info(f"Test F1: {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
            logging.info(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f} (misleading with imbalance)")
            logging.info(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f} | PR-AUC: {average_precision_score(y_test, y_prob):.4f}")
            logging.info(f"Baseline F1 (predict all 1): {baseline_f1:.4f}")
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            logging.info(f"Confusion matrix | TN: {tn} FP: {fp} FN: {fn} TP: {tp}")

            metric_artifact = ClassificationMetricArtifact(
                f1_score=f1, precision_score=precision, recall_score=recall)
            logging.info("Exited get_model_object_and_report method of ModelTrainer class")
            return model, metric_artifact
        except Exception as e:
            raise MyException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")
        try:
            train_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_test_file_path)
            logging.info(f"Loaded train {train_arr.shape} and test {test_arr.shape}")

            trained_model, metric_artifact = self.get_model_object_and_report(train=train_arr, test=test_arr)

            # quality gate on TEST F1 (the video used train accuracy)
            if metric_artifact.f1_score < self.model_trainer_config.expected_score:
                logging.info(f"Test F1 {metric_artifact.f1_score:.4f} is below expected score "
                             f"{self.model_trainer_config.expected_score}, model NOT saved")
                raise Exception("No model found with score above the expected score")
            logging.info(f"Test F1 {metric_artifact.f1_score:.4f} passed the gate "
                         f"({self.model_trainer_config.expected_score})")

            preprocessing_obj = load_object(self.data_transformation_artifact.transformed_object_file_path)
            my_model = MyModel(preprocessing_object=preprocessing_obj, trained_model_object=trained_model)
            save_object(self.model_trainer_config.trained_model_file_path, my_model)
            logging.info("Saved MyModel (preprocessor + trained model) as one object")

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            logging.info("Exited initiate_model_trainer method of ModelTrainer class")
            return model_trainer_artifact
        except Exception as e:
            raise MyException(e, sys) from e