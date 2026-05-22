from fastapi import APIRouter, Depends, HTTPException
from app.schemas.prediction_schema import PredictionRequest, PredictionResponse
from app.services.prediction_service import PredictionService
from app.config import settings
from app.utils.model_loader import ModelLoader

router = APIRouter()

def get_prediction_service() -> PredictionService:
    """Dependency injection provider for PredictionService."""
    return PredictionService()

@router.get("/")
def read_root():
    """Returns basic metadata and metadata status of the API."""
    return {
        "project_name": settings.PROJECT_NAME,
        "status": "ready",
        "version": settings.VERSION,
        "description": "API REST profesional para realizar predicciones de la especie de flor Iris utilizando Machine Learning."
    }

@router.get("/health")
def health_check():
    """
    Performs a health check, validating if the ML model is loaded
    and returns model performance metadata.
    """
    try:
        loader = ModelLoader()
        metadata = loader.get_metadata()
        return {
            "status": "healthy",
            "environment": settings.API_ENV,
            "model_info": {
                "loaded": True,
                "accuracy": metadata.get("metrics", {}).get("accuracy"),
                "features": metadata.get("feature_names", [])
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Health check failed: model is unavailable. Error: {str(e)}"
        )

@router.post("/predict", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service)
):
    """
    Executes inference on real-time inputs.
    Validates features and returns the classification results.
    """
    try:
        response = service.predict(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during model prediction: {str(e)}"
        )
