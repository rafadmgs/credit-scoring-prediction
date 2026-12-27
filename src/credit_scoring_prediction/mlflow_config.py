import mlflow
from pathlib import Path
from dotenv import load_dotenv
import os


# Define the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from the .env file located in the project root.
load_dotenv(PROJECT_ROOT / ".env")

# Define the default MLflow database path.
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

# Get the tracking URI from the environment or use the local SQLite database.
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)

# Configure the MLflow tracking URI.
mlflow.set_tracking_uri(TRACKING_URI)

# Get the experiment name from the environment or use the project default.
EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "Credit Scoring Prediction"
)

# Set the default MLflow experiment.
mlflow.set_experiment(EXPERIMENT_NAME)