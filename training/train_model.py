import os
import sys
import logging
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def train():
    logger.info("Starting model training process...")

    # 1. Load the Iris dataset
    logger.info("Loading Iris dataset from scikit-learn...")
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = list(iris.target_names)
    
    logger.info(f"Dataset loaded. Features: {feature_names}")
    logger.info(f"Target classes: {target_names}")

    # 2. Split dataset into train and test sets
    logger.info("Splitting dataset into train and test sets (80/20 split)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Initialize and train the classifier
    logger.info("Initializing RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    logger.info("Fitting the model on training data...")
    model.fit(X_train, y_train)

    # 4. Evaluate the model
    logger.info("Evaluating model on test data...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names)
    
    logger.info("--- Model Metrics ---")
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info("\n" + report)

    # 5. Define output directory and file path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.abspath(os.path.join(script_dir, "../app/models"))
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "model.joblib")
    
    # 6. Serialize and save the model package (model + metadata)
    model_package = {
        "model": model,
        "target_names": target_names,
        "feature_names": feature_names,
        "metrics": {
            "accuracy": float(accuracy),
        }
    }
    
    logger.info(f"Saving trained model package to {model_path}...")
    joblib.dump(model_package, model_path)
    logger.info("Model training and serialization completed successfully!")

if __name__ == "__main__":
    train()
