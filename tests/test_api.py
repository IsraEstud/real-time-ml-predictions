from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_read_root():
    """
    Test the GET / endpoint returns correct metadata and structure.
    """
    response = client.get("/")
    assert response.status_code == 200
    json_data = response.json()
    assert "project_name" in json_data
    assert json_data["status"] == "ready"
    assert "version" in json_data
    assert "description" in json_data

def test_health_check():
    """
    Test GET /health returns healthy status and loaded model metadata.
    """
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert json_data["environment"] == "development"
    assert "model_info" in json_data
    assert json_data["model_info"]["loaded"] is True
    assert isinstance(json_data["model_info"]["accuracy"], float)
    assert len(json_data["model_info"]["features"]) == 4

def test_predict_success():
    """
    Test POST /predict successfully classifies a Setosa flower sample.
    """
    payload = {
        "feature_1": 5.1,
        "feature_2": 3.5,
        "feature_3": 1.4,
        "feature_4": 0.2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["prediction"] == 0
    assert json_data["predicted_class"] == "setosa"
    assert json_data["success"] is True

def test_predict_validation_missing_feature():
    """
    Test POST /predict returns 422 if a feature is missing from payload.
    """
    payload = {
        "feature_1": 5.1,
        "feature_2": 3.5,
        "feature_3": 1.4
        # feature_4 is missing
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    json_data = response.json()
    assert json_data["success"] is False
    assert json_data["error"] == "Validation Error"
    assert any("feature_4" in err["field"] for err in json_data["details"])

def test_predict_validation_invalid_type():
    """
    Test POST /predict returns 422 if a feature has an invalid data type (string).
    """
    payload = {
        "feature_1": "not-a-number",
        "feature_2": 3.5,
        "feature_3": 1.4,
        "feature_4": 0.2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    json_data = response.json()
    assert json_data["success"] is False
    assert json_data["error"] == "Validation Error"

def test_predict_validation_out_of_bounds():
    """
    Test POST /predict returns 422 if a feature value is out of valid bounds (negative or too high).
    """
    payload = {
        "feature_1": -1.0,  # invalid (ge=0.1)
        "feature_2": 3.5,
        "feature_3": 1.4,
        "feature_4": 20.0   # invalid (le=15.0)
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    json_data = response.json()
    assert json_data["success"] is False
    assert json_data["error"] == "Validation Error"
