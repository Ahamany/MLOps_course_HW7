import argparse
import os
from importlib.metadata import version

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from homework.registry import EXPERIMENT_NAME, MODEL_NAME, configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register a Wine classifier.")
    parser.add_argument("C", type=float, nargs="?", default=1.0, help="inverse regularization strength")
    args = parser.parse_args()

    features, targets = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        features, targets, test_size=0.25, random_state=42, stratify=targets
    )

    # Keep the exported model environment independent of the ONNX toolchain.
    os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")
    configure_tracking()
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run() as run:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=500))
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        mlflow.log_param("C", args.C)
        mlflow.log_metric("accuracy", accuracy)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            serialization_format="skops",
            pip_requirements=[
                *mlflow.sklearn.get_default_pip_requirements(include_skops=True),
                f"numpy=={version('numpy')}",
            ],
            input_example=X_test[:1],
        )

    print(f"C={args.C:g}, test accuracy={accuracy:.4f}")
    print(f"Run ID: {run.info.run_id}")
    print(f"Registered {MODEL_NAME} version {info.registered_model_version}")


if __name__ == "__main__":
    main()
