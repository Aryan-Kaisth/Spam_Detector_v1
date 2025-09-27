# 🚀 Spam Detector v1

A production-ready Spam detection system. This project leverages a modular Python code structure, NLP preprocessing, and machine learning pipelines to classify messages as **Spam** or **Ham (legitimate)** with high precision.
This project is basically version 1 or v1
---

## 🎯 Problem Statement

Spam is a pervasive issue in today's digital communication landscape, affecting both personal users and organizations. These unsolicited messages not only cause inconvenience but can also lead to phishing attacks, fraud, and data breaches.  

The **Spam Detector v1** project addresses this problem by building a robust machine learning-based system capable of automatically detecting spam messages with **97% accuracy and 100% precision**. The system is designed to be:

- **Fast** – using asynchronous FastAPI and Uvicorn for rapid response.  
- **Accurate** – achieving **precision of 1 for spam detection**, ensuring minimal false positives.  
- **Production-ready** – Dockerized for deployment on cloud platforms like Render.  

---

## 📦 Dataset

The project uses the **SMS Spam Collection dataset** from Kaggle, which contains **5,574 SMS messages in English** labeled as `ham` (legitimate) or `spam`.  

- **Ham**: Legitimate messages from friends, banks, or organizations.  
- **Spam**: Unsolicited messages, often promotional or malicious in nature.  

This dataset provides a real-world benchmark for SMS spam detection tasks.

---

## 🔧 Features & Highlights

1. **Modular Python Architecture**
   - Project structured according to **industry standards** with moduler pipelines, utils, and components, etc.  
   - Ensures maintainability, scalability, and testability.  

2. **Advanced Text Preprocessing**
   - Tokenization, punctuation removal, stopwords filtering, and lemmatization using NLTK.  
   - TF-IDF vectorization to convert textual data into numerical features for ML algorithms.  

3. **Machine Learning Pipeline**
   - Uses **Multinomial Naive Bayes (MNB)** classifier.  
   - Integrated into a pipeline with preprocessing and vectorization for seamless predictions.  

4. **Web App Interface and backend**
   - FastAPI backend serving an HTML + CSS frontend.  
   - Pydantic validation ensures input messages are clean and safe.  
   - Asynchronous Uvicorn server ensures **fast API responses**.  

5. **Evaluation Metrics**
   - **Accuracy**: 97%  
   - **Precision (spam)**: 1  
   - Minimal false positives for reliable real-world usage.  

6. **Deployment Ready**
   - Fully **Dockerized** for easy deployment.  
   - Can be pushed to GitHub and deployed on cloud services like Render.