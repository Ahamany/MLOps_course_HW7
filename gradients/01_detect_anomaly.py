import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a non-finite gradient from masked log.")
    parser.add_argument("--anomaly", action="store_true", help="enable autograd anomaly detection")
    parser.add_argument("--fix", action="store_true", help="replace excluded values before taking log")
    args = parser.parse_args()

    values = torch.tensor([1.0, 0.0, 4.0], requires_grad=True)
    valid = values > 0
    with torch.autograd.set_detect_anomaly(args.anomaly):
        log_input = torch.where(valid, values, 1.0) if args.fix else values
        loss = torch.where(valid, log_input.log(), 0.0).sum()
        print(f"Loss: {loss.item():.6f}", flush=True)
        loss.backward()

    print(f"Gradients: {values.grad.tolist()}")


if __name__ == "__main__":
    main()
