from pathlib import Path

import torch
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def main() -> None:
    output = Path("models/efficientnet_b0_pt.onnx")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).eval()
    example = torch.rand(1, 3, 224, 224)
    print(f"Parameters: {sum(param.numel() for param in model.parameters()):,}")
    print(f"Input shape: {tuple(example.shape)}")

    torch.onnx.export(
        model,
        (example,),
        output,
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
