import os
import joblib
import logging
from typing import Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    _model_package: Optional[Dict[str, Any]] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load_model(self) -> Dict[str, Any]:
        """
        Loads the model package from the configured path.
        Caches the model package in memory after the first load.
        """
        if self._model_package is not None:
            return self._model_package

        model_path = settings.MODEL_PATH
        # Resolve to absolute path if it is relative
        if not os.path.isabs(model_path):
            # Assumes project root is the parent directory of 'app'
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_path = os.path.join(project_root, model_path)

        logger.info(f"Loading ML model from path: {model_path}")
        
        if not os.path.exists(model_path):
            error_msg = f"Model file not found at: {model_path}. Please run training first!"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        try:
            self._model_package = joblib.load(model_path)
            logger.info("ML model package successfully loaded into memory.")
            
            # Simple validation of loaded structure
            required_keys = {"model", "target_names"}
            if not all(k in self._model_package for k in required_keys):
                raise ValueError("Model package structure is invalid. Missing 'model' or 'target_names'.")
                
            return self._model_package
        except Exception as e:
            logger.error(f"Error loading model package: {str(e)}")
            raise e

    def get_model(self):
        """Returns the actual scikit-learn model object."""
        package = self.load_model()
        return package["model"]

    def get_target_names(self):
        """Returns the class target names (e.g. ['setosa', 'versicolor', 'virginica'])."""
        package = self.load_model()
        return package["target_names"]
        
    def get_metadata(self) -> Dict[str, Any]:
        """Returns metadata stored with the model, if any."""
        package = self.load_model()
        return {
            "metrics": package.get("metrics", {}),
            "feature_names": package.get("feature_names", [])
        }
