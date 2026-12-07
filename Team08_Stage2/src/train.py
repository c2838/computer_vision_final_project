"""訓練選定架構與策略，保留最佳 Validation Macro F1 checkpoint。"""

import argparse
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform

import torch
from torch.utils.data import DataLoader

from evaluate import classification_metrics, score, update_confusion
from model import (
    ARCHITECTURES, CLASSES, MEAN, SIZE, STD, STRATEGIES, build_model,
    backbone_weight, classification_head, weight_source,
    classification_dataset, seed_everything, set_training_mode,
)


def train_epoch(model, loader, optimizer, device, strategy):
    set_training_mode(model, strategy)
    matrix = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    loss_sum = 0.0
    for inputs, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs.to(device))
        loss = torch.nn.functional.cross_entropy(outputs, targets.to(device))
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError("訓練 loss 為 NaN 或 Inf")
        loss.backward()
        optimizer.step()
        loss_sum += loss_value * targets.numel()
        update_confusion(matrix, targets, outputs.argmax(dim=1))
    metrics = classification_metrics(matrix)
    return {**metrics, "loss": loss_sum / metrics["samples"]}


def save_curves(rows, output):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    epochs = [row["epoch"] for row in rows]
    for ax, key, label in zip(axes, ("loss", "macro_f1"), ("Cross-entropy loss", "Macro F1")):
        for split in ("train", "validation"):
            ax.plot(epochs, [row[f"{split}_{key}"] for row in rows], ".-", label=split)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def train(args):
    if not args.smoke and not args.shared_settings_confirmed:
        raise ValueError("正式實驗前請和易軒對齊設定，確認後加 --shared-settings-confirmed")
    device = torch.device(args.device)
    seed_everything(args.seed)
    train_set = classification_dataset(args.data, "train", args.smoke)
    val_set = classification_dataset(args.data, "validation", args.smoke)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch)
    model = build_model(args.strategy, pretrained=True, architecture=args.architecture).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    # 用分類頭更新量和主幹代表性參數檢查策略是否接對。
    head = classification_head(model)
    head_before = head.weight.detach().cpu().clone()
    feature_weight = backbone_weight(model)
    feature_before = feature_weight.detach().cpu().clone()
    config = {
        "architecture": args.architecture, "strategy": args.strategy,
        "pretrained_source": weight_source(args.architecture), "class_order": list(CLASSES),
        "input_size": SIZE, "normalization_mean": MEAN, "normalization_std": STD,
        "seed": args.seed, "optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
        "batch": args.batch, "epochs": 1 if args.smoke else args.epochs, "smoke": args.smoke,
        "device": str(device), "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "matplotlib")},
        "train_images": len(train_set), "validation_images": len(val_set),
        "checkpoint_file": f"{args.architecture.lower()}.pth",
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "training.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows = []
    best = -1.0
    for epoch in range(1, config["epochs"] + 1):
        trained = train_epoch(model, train_loader, optimizer, device, args.strategy)
        validated, _ = score(model, val_loader, device)
        if not math.isfinite(validated["loss"]):
            raise RuntimeError("Validation loss 為 NaN 或 Inf")
        row = {"epoch": epoch}
        for split, metrics in (("train", trained), ("validation", validated)):
            row.update({f"{split}_{key}": value for key, value in metrics.items()})
        rows.append(row)
        print(json.dumps(row), flush=True)
        # 嚴格大於才換 checkpoint，因此 F1 相同時會保留較早 epoch。
        if validated["macro_f1"] > best:
            best = validated["macro_f1"]
            target = args.out / config["checkpoint_file"]
            temporary = target.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "class_order": list(CLASSES),
                        "strategy": args.strategy, "epoch": epoch, "macro_f1": best,
                        "smoke": args.smoke, "architecture": args.architecture}, temporary)
            temporary.replace(target)
        with (args.out / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    head_changed = not torch.equal(head_before, head.weight.detach().cpu())
    feature_changed = not torch.equal(feature_before, feature_weight.detach().cpu())
    if not head_changed or feature_changed != (args.strategy == "full_finetuning"):
        raise RuntimeError("分類頭或主幹的更新狀態與選定策略不符")
    (args.out / "strategy_checks.json").write_text(
        json.dumps({"head_changed": head_changed,
                    "backbone_conv0_changed" if args.architecture == "DenseNet121" else "backbone_conv1_changed": feature_changed}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_curves(rows, args.out / "curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="DenseNet121")
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="cpu、mps 或 cuda:0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shared-settings-confirmed", action="store_true")
    train(parser.parse_args())
