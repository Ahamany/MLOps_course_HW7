import argparse

from mlflow import MlflowClient

from homework.registry import MODEL_NAME, configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Set a legacy MLflow model stage.")
    parser.add_argument("version", type=int)
    parser.add_argument("stage", choices=("None", "Staging", "Production", "Archived"))
    args = parser.parse_args()

    configure_tracking()
    client = MlflowClient()
    client.transition_model_version_stage(MODEL_NAME, str(args.version), args.stage)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    for version in sorted(versions, key=lambda item: int(item.version)):
        print(f"Version {version.version}: {version.current_stage}")


if __name__ == "__main__":
    main()
