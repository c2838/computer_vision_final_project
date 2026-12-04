"""Reload the submission checkpoint and score all public validation images."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import CLASS_ORDER, ClassificationData
from .model import ScratchCNN


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["class_order"] != list(CLASS_ORDER):
        raise ValueError("Checkpoint class order differs from the fixed order")
    model = ScratchCNN(dropout=checkpoint["dropout"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def evaluate_checkpoint(path: Path, data_root: Path, batch_size: int = 32):
    from .train import validate
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(path, device)
    dataset = ClassificationData(data_root, "validation", augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    loss, metrics, y_true, y_pred = validate(model, loader, device)
    if metrics["samples"] != 270:
        raise ValueError(f"Expected 270 validation images, found {metrics['samples']}")
    return {"checkpoint_run_id": checkpoint["run_id"], "checkpoint_epoch": checkpoint["epoch"],
            "validation_loss": loss, **metrics}, [
        {"image_id": path.stem, "true": int(y), "pred": int(p)}
        for (path, _), y, p in zip(dataset.samples, y_true, y_pred)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/final_validation.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    path = args.config.parent / config["checkpoint_file"]
    metrics, predictions = evaluate_checkpoint(path, args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"metrics": metrics, "predictions": predictions}, indent=2),
                           encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
