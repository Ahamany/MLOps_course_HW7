import argparse

from mlflow import MlflowClient

from homework.registry import MODEL_NAME, configure_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Point a model alias to a Wine classifier version.")
    parser.add_argument("alias")
    parser.add_argument("version", type=int)
    args = parser.parse_args()

    configure_tracking()
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, args.alias, str(args.version))
    version = client.get_model_version_by_alias(MODEL_NAME, args.alias)
    print(f"{MODEL_NAME}@{args.alias} -> version {version.version}")


if __name__ == "__main__":
    main()
