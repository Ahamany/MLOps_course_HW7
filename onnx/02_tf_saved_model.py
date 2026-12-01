from pathlib import Path

import tensorflow as tf


def main() -> None:
    output = Path("models/efficientnet_b0_saved_model")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.applications.EfficientNetB0(weights="imagenet")
    print(f"Parameters: {model.count_params():,}")
    print(f"Input shape: {model.input_shape}")

    model.export(
        output,
        input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32, name="image")],
        verbose=False,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
