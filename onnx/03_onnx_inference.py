import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights

WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1


def predict(path: Path, image: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_tensor = session.get_inputs()[0]
    print(f"{path} | input {input_tensor.name}: {input_tensor.shape}")
    return session.run(None, {input_tensor.name: image})[0][0]


def show_top3(title: str, probabilities: np.ndarray) -> None:
    print(title)
    for index in np.argsort(probabilities)[-3:][::-1]:
        print(f"  {WEIGHTS.meta['categories'][index]:24s} {probabilities[index]:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run both EfficientNet-B0 ONNX models on an image.")
    parser.add_argument("image", type=Path, nargs="?", default=Path("data/astronaut.png"))
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert("RGB")

    # Torchvision applies its ImageNet normalization and produces NCHW.
    pytorch_input = WEIGHTS.transforms()(image).unsqueeze(0).numpy()
    logits = predict(Path("models/efficientnet_b0_pt.onnx"), pytorch_input)
    exponentials = np.exp(logits - logits.max())
    show_top3("PyTorch -> ONNX", exponentials / exponentials.sum())

    # Keras normalizes RGB values in [0, 255] inside the model and returns softmax.
    keras_input = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)[None]
    probabilities = predict(Path("models/efficientnet_b0_tf.onnx"), keras_input)
    show_top3("TensorFlow -> ONNX", probabilities)


if __name__ == "__main__":
    main()
