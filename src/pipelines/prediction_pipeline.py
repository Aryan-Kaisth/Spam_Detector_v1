import os, sys
from src.logger import logging
from src.exception import CustomException
from src.utils import load_object


class PredictionPipeline:
    def __init__(self):
        try:
            preprocessor_path = os.path.join("artifacts", "data_transformation", "preprocessor.pkl")
            model_path = os.path.join("artifacts", "model_trainer", "naivebayes.pkl")

            # Load objects
            self.preprocessor = load_object(preprocessor_path)
            self.model = load_object(model_path)

            logging.info("Prediction Pipeline-> Preprocessor and Model loaded successfully for prediction pipeline")

        except Exception as e:
            logging.error("Prediction Pipeline-> Failed to initialize PredictionPipeline")
            raise CustomException(e, sys)

    def predict(self, features):
        """
        Make predictions on raw features.
        Args:
            features (pd.DataFrame): Input features in DataFrame format (same schema as training data).
        Returns:
            np.ndarray: Predictions
        """
        try:
            logging.info("Prediction Pipeline-> Features has been transformed")
            transformed_features = self.preprocessor.transform(features)
            preds = self.model.predict(transformed_features)
            logging.info(f"Prediction Pipeline-> Prediction has been made {preds}")
            return preds

        except Exception as e:
            logging.error("Prediction Pipeline-> Prediction failed in PredictionPipeline")
            raise CustomException(e, sys)
