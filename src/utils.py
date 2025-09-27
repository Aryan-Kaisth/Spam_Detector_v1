import os, sys
from src.logger import logging
from src.exception import CustomException
import joblib

import os
import sys
import joblib
from src.logger import logging
from src.exception import CustomException


def load_object(file_path: str):
    """
    Loads a serialized object (e.g., model, transformer) from a .pkl file.
    
    Args:
        file_path (str): Path to the pickle file.

    Returns:
        object: The loaded Python object.

    Raises:
        CustomException: If file not found or loading fails.
    """
    try:
        if not os.path.exists(file_path):
            logging.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"No such file: {file_path}")

        obj = joblib.load(file_path)
        logging.info(f"Object loaded successfully from {file_path}")
        return obj

    except Exception as e:
        logging.error(f"Error occurred while loading object from {file_path}")
        raise CustomException(e, sys)
