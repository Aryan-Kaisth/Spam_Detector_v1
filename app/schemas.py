from pydantic import BaseModel, Field, StrictStr, field_validator
from typing import Literal, Optional

class TextRequest(BaseModel):
    """
    Schema for incoming requests to the Spam Classifier API.
    
    Attributes:
        message (str): The text message submitted by the user for spam detection.
    """
    message: StrictStr = Field(
        ...,
        title="Message Text",
        description="The text content that you want to classify as Spam or Ham.",
        example="Congratulations! You've won a free iPhone. Click here!",
        strict=True,
        min_length=10,
        
    )

class TextResponse(BaseModel):
    """
    Schema for responses returned by the Spam Classifier API.
    
    Attributes:
        prediction (Literal['Spam', 'Ham']): The classification label predicted by the model.
        confidence (Optional[float]): Optional confidence score between 0 and 1 indicating 
                                      the certainty of the prediction.
    """
    prediction: Literal["Spam", "Ham"] = Field(
        ...,
        title="Prediction Result",
        description="The predicted label for the given message."
    )
