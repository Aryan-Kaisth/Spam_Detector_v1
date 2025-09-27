# 1. Use official Python image
FROM python:3.11

# 2. Set working directory inside container
WORKDIR /app

# 3. Copy project files first (setup.py, requirements.txt, etc.)
COPY . .

# 4. Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 5. Install dependencies from requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 6. Install NLTK corpora
RUN python -m nltk.downloader -d /usr/local/share/nltk_data $(cat nltk.txt)

# 7. Expose the app port
EXPOSE 8000

# 8. Run the FastAPI app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
