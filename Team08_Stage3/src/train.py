"""訓練 YOLO11n 並保存可追溯的執行紀錄。"""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil

from model import PRETRAINED_SOURCE, WEIGHTS, load_detector, runtime_dataset


def train(args):
    data = args.data.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {
        "imgsz": args.imgsz, "epochs": 1 if args.smoke else args.epochs,
        "batch": args.batch, "patience": args.patience, "seed": args.seed,
        "device": args.device, "workers": 0, "deterministic": True,
        "iou": 0.70, "plots": True,
    }
    metadata = {
        "detector": "YOLO11n", "backbone": "YOLO11n (Ultralytics yolo11.yaml, scale n)",
        "pretrained_source": PRETRAINED_SOURCE,
        "initial_weights": Path(args.weights).name, "smoke": args.smoke,
        "settings": settings, "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics")},
        "checkpoint_selection": "Ultralytics trainer 的 best.pt，由所安裝版本內建的 validation fitness 決定",
    }
    (args.out / "training.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    detector = load_detector(args.weights)
    with runtime_dataset(data) as config:
        detector.train(data=str(config), project=str(args.out.resolve()), name="ultralytics", **settings)
    trainer = detector.trainer
    if not trainer.best.is_file():
        raise RuntimeError("本次訓練沒有產出 best.pt")
    # 試跑與正式訓練都要求訓練紀錄含有限的 loss。
    import csv

    with Path(trainer.csv).open(encoding="utf-8", newline="") as logs:
        rows = list(csv.DictReader(logs, skipinitialspace=True))
    loss_columns = [key for key in rows[0] if key.strip().startswith("train/") and "loss" in key] if rows else []
    if not loss_columns or any(not math.isfinite(float(row[key])) for row in rows for key in loss_columns):
        raise RuntimeError("訓練紀錄缺少 loss 或含有 NaN/Inf")
    shutil.copy2(trainer.best, args.out / "stage3_model.pt")
    print(f"完成 {len(rows)} 個 epoch，模型在 {args.out / 'stage3_model.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--device", default="cpu", help="cpu、mps 或 CUDA 裝置編號，例如 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())
