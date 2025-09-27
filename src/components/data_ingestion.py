import os, sys
import pandas as pd
from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from src.components.data_transformation import DataTransformation


@dataclass
class DataIngestionConfig:
    train_data_path = os.path.join("artifacts/data_ingestion", "train.csv")
    test_data_path = os.path.join("artifacts/data_ingestion", "test.csv")
    raw_data_path = os.path.join("artifacts/data_ingestion", "raw.csv")

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()
    
    def initiate_data_ingestion(self):
        logging.info("Data ingestion-> Data ingestion started")
        try:
            logging.info("Data ingestion-> Reading the data from the respective source")
            data = pd.read_csv(r"/home/aryan/AI/Daily/data/spam.csv", encoding="latin1")
            logging.info("Data ingestion-> Data reading completed")

            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            data.to_csv(self.ingestion_config.raw_data_path, index=False)
            logging.info("Data ingestion-> Raw data saved in artifacts")

            train_set, test_set = train_test_split(data, test_size=0.2, random_state=42)
            logging.info("Data ingestion-> Data splitted into train and test set")

            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            logging.info("Data ingestion-> train data saved in artifacts")
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)
            logging.info("Data ingestion-> test data saved in artifacts")

            logging.info("Data ingestion-> Data ingestion completed")
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logging.error("Data ingestion-> Error occured in data ingestion stage")
            raise CustomException(e, sys)