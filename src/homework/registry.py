import os

import mlflow

EXPERIMENT_NAME = "wine"
MODEL_NAME = "wine-classifier"


def configure_tracking() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
