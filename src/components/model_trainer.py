# src/components/model_trainer.py
import os, sys
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, precision_score
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException

@dataclass
class ModelTrainerConfig:
    model_file_path = os.path.join("artifacts", "model_trainer", "naivebayes.pkl")

class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()
        # Make sure directory exists
        os.makedirs(os.path.dirname(self.config.model_file_path), exist_ok=True)

    def initiate_model_trainer(self, X_train, X_test, y_train, y_test):
        """
        Trains a Multinomial Naive Bayes model and evaluates it.
        Saves the trained model as a pickle file.
        Returns the accuracy and classification report.
        """
        try:
            logging.info("Model Trainer-> Model training started")
            # Initialize model
            model = MultinomialNB()

            # Train model
            model.fit(X_train, y_train)
            logging.info("Model Trainer-> Model training completed")

            # Predict on test set
            y_pred = model.predict(X_test)

            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            logging.info(f"Model Trainer-> Model Accuracy: {accuracy}")
            logging.info(f"Model Trainer-> Classification Report:\n{report}")
            logging.info(f"Model Trainer-> Precision Score:\n{precision}")

            # Save model
            joblib.dump(model, self.config.model_file_path)
            logging.info(f"Model Trainer-> Trained model saved at: {self.config.model_file_path}")

            return model, accuracy, report

        except Exception as e:
            logging.error("Model Trainer-> Error in model training")
            raise CustomException(e, sys)