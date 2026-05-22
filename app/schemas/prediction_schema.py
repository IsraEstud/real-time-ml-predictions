from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    feature_1: float = Field(..., description="Sepal length in cm (Iris dataset feature 1)", ge=0.1, le=15.0)
    feature_2: float = Field(..., description="Sepal width in cm (Iris dataset feature 2)", ge=0.1, le=15.0)
    feature_3: float = Field(..., description="Petal length in cm (Iris dataset feature 3)", ge=0.1, le=15.0)
    feature_4: float = Field(..., description="Petal width in cm (Iris dataset feature 4)", ge=0.1, le=15.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "feature_1": 5.1,
                "feature_2": 3.5,
                "feature_3": 1.4,
                "feature_4": 0.2
            }
        }
    }

class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="Numerical prediction index (0, 1, or 2)")
    predicted_class: str = Field(..., description="Textual prediction label (e.g., 'setosa', 'versicolor', 'virginica')")
    success: bool = Field(..., description="Indicates if the inference operation completed successfully")

    model_config = {
        "json_schema_extra": {
            "example": {
                "prediction": 0,
                "predicted_class": "setosa",
                "success": True
            }
        }
    }
