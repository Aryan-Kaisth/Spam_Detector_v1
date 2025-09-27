import os, sys
from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from dataclasses import dataclass


if __name__ == "__main__":
    try:
        logging.info("Pipeline execution started")

        # Data Ingestion
        obj = DataIngestion()
        train_data_path, test_data_path = obj.initiate_data_ingestion()
        logging.info(f"Training Pipeline-> Data ingestion completed. Train: {train_data_path}, Test: {test_data_path}")

        # Data Transformation
        data_transformation = DataTransformation()
        X_train, X_test, y_train, y_test = data_transformation.initiate_data_transformation(
            train_data_path, test_data_path
        )
        logging.info("Training Pipeline-> Data transformation completed")

        # Model Training
        model_training = ModelTrainer()
        model_training.initiate_model_trainer(X_train, X_test, y_train, y_test)
        logging.info("Training Pipeline-> Model training completed successfully")

    except Exception as e:
        logging.error("Training Pipeline-> Pipeline execution failed")
        raise CustomException(e, sys)
