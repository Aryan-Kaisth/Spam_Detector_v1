# src/components/data_transformation.py
import os
import sys
import pandas as pd
import string
import joblib
import nltk
from dataclasses import dataclass
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from src.logger import logging
from src.exception import CustomException

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "data_transformation", "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()
        self.stop_words = set(stopwords.words("english"))
        self.lemma = WordNetLemmatizer()
        os.makedirs(os.path.dirname(self.config.preprocessor_obj_file_path), exist_ok=True)

    def preprocess(self, text: str) -> str:
        """
        Lowercase, tokenize, remove stopwords/punctuation, and lemmatize.
        Returns a cleaned string ready for TF-IDF vectorization.
        """
        try:
            text = str(text).lower()
            tokens = nltk.word_tokenize(text)
            tokens = [w for w in tokens if w not in self.stop_words and w not in string.punctuation]
            tokens = [self.lemma.lemmatize(w) for w in tokens]
            return " ".join(tokens)
        except Exception as e:
            logging.error("Error in preprocessing")
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path: str, test_path: str):
        """
        Reads train/test CSV, keeps only 'v1' and 'v2', renames them,
        applies TF-IDF vectorization, and saves the vectorizer.
        Returns TF-IDF matrices and labels.
        """
        try:
            logging.info("DataTransformation-> Reading train and test data")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            # Keep only relevant columns and rename
            train_df = train_df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
            test_df = test_df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
            logging.info(f"DataTransformation-> Columns after filtering & renaming: {train_df.columns.tolist()}")

            # TF-IDF vectorization
            logging.info("DataTransformation-> Initialising a tf-idf vectorizer")
            vectorizer = TfidfVectorizer(preprocessor=self.preprocess)
            X_train = vectorizer.fit_transform(train_df["text"])
            X_test = vectorizer.transform(test_df["text"])
            logging.info("DataTransformation-> Successfully converted the text into tf-idf vectors")

            # Save vectorizer for inference
            joblib.dump(vectorizer, self.config.preprocessor_obj_file_path)
            logging.info(f"DataTransformation-> TF-IDF vectorizer saved at {self.config.preprocessor_obj_file_path}")

            y_train = train_df["label"].map({"ham": 0, "spam": 1})
            y_test = test_df["label"].map({"ham": 0, "spam": 1})

            logging.info("DataTransformation-> X_train, X_test, y_train, y_test has been successfully returned")
            return X_train, X_test, y_train, y_test

        except Exception as e:
            logging.error("DataTransformation-> Error in data transformation")
            raise CustomException(e, sys)