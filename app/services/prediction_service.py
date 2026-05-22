import numpy as np
import logging
from app.schemas.prediction_schema import PredictionRequest, PredictionResponse
from app.utils.model_loader import ModelLoader

logger = logging.getLogger(__name__)

class PredictionService:
    def __init__(self):
        self.model_loader = ModelLoader()

    def predict(self, request_data: PredictionRequest) -> PredictionResponse:
        """
        Executes ML inference using the cached model.
        
        Args:
            request_data: Validated prediction request data.
            
        Returns:
            PredictionResponse containing the prediction index and class string.
        """
        try:
            # Load model and class mapping
            model = self.model_loader.get_model()
            target_names = self.model_loader.get_target_names()

            # Extract features as 2D array
            features = np.array([[
                request_data.feature_1,
                request_data.feature_2,
                request_data.feature_3,
                request_data.feature_4
            ]])

            logger.info(f"Running inference for features: {features.tolist()}")

            # Perform prediction
            prediction_idx = int(model.predict(features)[0])
            predicted_class = target_names[prediction_idx]

            logger.info(f"Prediction success. Result index: {prediction_idx}, class: {predicted_class}")

            return PredictionResponse(
                prediction=prediction_idx,
                predicted_class=predicted_class,
                success=True
            )
        except Exception as e:
            logger.error(f"Inference execution failed: {str(e)}")
            raise e
