import argparse

import mlflow.pyfunc
from sklearn.datasets import load_wine

from homework.registry import configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a Wine class with a registered model.")
    parser.add_argument("uri", help="MLflow model URI, such as models:/wine-classifier@champion")
    parser.add_argument("--sample-index", type=int, default=0, help="row index in the Wine dataset")
    args = parser.parse_args()

    wine = load_wine()
    if not 0 <= args.sample_index < len(wine.data):
        parser.error(f"--sample-index must be between 0 and {len(wine.data) - 1}")
    sample = wine.data[[args.sample_index]]
    expected = wine.target_names[wine.target[args.sample_index]]

    configure_tracking()
    model = mlflow.pyfunc.load_model(args.uri)
    predicted = wine.target_names[int(model.predict(sample)[0])]
    print(f"Loaded: {args.uri}")
    print(f"Run ID: {model.metadata.run_id}")
    print(f"Prediction: {predicted} (dataset label: {expected})")


if __name__ == "__main__":
    main()
