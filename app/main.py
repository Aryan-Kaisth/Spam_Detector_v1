from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from app.schemas import TextRequest, TextResponse
from src.pipelines.prediction_pipeline import PredictionPipeline
from fastapi.responses import HTMLResponse
from src.logger import logging
from src.exception import CustomException
from fastapi.exceptions import HTTPException

app = FastAPI(title="Spam Classifier")

# Mount static folder for CSS/JS/images
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates folder for HTML files
templates = Jinja2Templates(directory="templates")

# Initialize pipeline once
pipeline = PredictionPipeline()


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the front-end HTML page"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_model=TextResponse)
async def predict_spam(text: TextRequest):
    """
    Predict if a message is Spam or Ham
    """
    try:
        logging.info(f"Received message for prediction: {text.message}")
        # Get prediction
        pred = pipeline.predict([text.message])[0]
        label = "Spam" if pred == 1 else "Ham"
        logging.info(f"Prediction result: {label}")

        return TextResponse(prediction=label)

    except CustomException as e:
        logging.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed! Please enter a valid input")
