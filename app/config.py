import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Iris Species Prediction API"
    VERSION: str = "1.0.0"
    API_ENV: str = "development"
    MODEL_PATH: str = "app/models/model.joblib"

    # SettingsConfigDict supports reading from .env files
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Create a singleton settings object
settings = Settings()
