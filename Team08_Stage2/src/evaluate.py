"""重載 Stage 2 checkpoint 並輸出分類指標、混淆矩陣與推論時間。"""

import argparse
import csv
import json
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from model import CLASSES, build_model, classification_dataset


def update_confusion(matrix, targets, predictions):
    # 一維索引的前半是實際類別，後半是預測類別，最後轉回 6×6。
    classes = len(CLASSES)
    flat_indices = targets.detach().cpu() * classes + predictions.detach().cpu()
    matrix += torch.bincount(flat_indices, minlength=classes ** 2).reshape(classes, classes)


def classification_metrics(matrix):
    true_positive = matrix.diag().tolist()
    actual = matrix.sum(dim=1).tolist()
    predicted = matrix.sum(dim=0).tolist()
    precision = [hits / total if total else 0.0 for hits, total in zip(true_positive, predicted)]
    recall = [hits / total if total else 0.0 for hits, total in zip(true_positive, actual)]
    f1 = [2 * p * r / (p + r) if p + r else 0.0 for p, r in zip(precision, recall)]
    return {
        "samples": sum(actual), "accuracy": sum(true_positive) / sum(actual),
        "macro_precision": mean(precision), "macro_recall": mean(recall), "macro_f1": mean(f1),
    }


@torch.inference_mode()
def score(model, loader, device):
    model.eval()
    matrix = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    loss = 0.0
    for inputs, targets in loader:
        outputs = model(inputs.to(device))
        loss += torch.nn.functional.cross_entropy(outputs, targets.to(device), reduction="sum").item()
        update_confusion(matrix, targets, outputs.argmax(dim=1))
    metrics = classification_metrics(matrix)
    return {**metrics, "loss": loss / metrics["samples"]}, matrix


@torch.inference_mode()
def time_inference(model, dataset, device):
    # 先把已前處理的 tensor 移到裝置。計時只涵蓋模型與同步完成。
    samples = [dataset[index][0].unsqueeze(0) for index in range(min(50, len(dataset)))]

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    example = samples[0].to(device)
    for _ in range(5):
        model(example)
    synchronize()
    times = []
    for sample in samples:
        sample = sample.to(device)
        synchronize()
        start = perf_counter()
        model(sample)
        synchronize()
        times.append((perf_counter() - start) * 1000)
    return {"inference_ms_per_image": mean(times), "timing_images": len(times), "timing_batch": 1,
            "timing_scope": "model forward and device synchronization, excludes input transfer and preprocessing",
            "device": str(device), "system": platform.platform(),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()}


def evaluate(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(checkpoint["class_order"]) != CLASSES:
        raise ValueError("checkpoint 的類別順序與題目不符")
    if checkpoint["smoke"] != args.smoke:
        raise ValueError("試跑模型須加 --smoke，正式模型使用完整 Validation")
    # 原始群軒版本的 checkpoint 未寫 architecture，保留 DenseNet121 相容性。
    architecture = checkpoint.get("architecture", "DenseNet121")
    model = build_model(checkpoint["strategy"], pretrained=False, architecture=architecture)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    dataset = classification_dataset(args.data, "validation", args.smoke)
    metrics, matrix = score(model, DataLoader(dataset, batch_size=args.batch), device)
    # 先檢查驗證集筆數和 checkpoint 記錄的分數，再產出報告用檔案。
    if metrics["samples"] != len(dataset) or abs(metrics["macro_f1"] - checkpoint["macro_f1"]) > 1e-6:
        raise RuntimeError("Validation 筆數或 Macro F1 與訓練紀錄不符，請檢查資料、裝置與套件版本")
    metrics = {**metrics, **time_inference(model, dataset, device),
               "architecture": architecture, "strategy": checkpoint["strategy"],
               "best_epoch": checkpoint["epoch"], "checkpoint_bytes": args.checkpoint.stat().st_size,
               "total_parameters": sum(p.numel() for p in model.parameters()),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *CLASSES])
        writer.writerows((name, *row) for name, row in zip(CLASSES, matrix.tolist()))
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(figsize=(8, 7), layout="constrained")
    chart = axes.imshow(matrix.numpy(), cmap="Blues")
    axes.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    axes.set_yticks(range(len(CLASSES)), CLASSES)
    axes.set(xlabel="Predicted class", ylabel="Actual class")
    for row, values in enumerate(matrix.tolist()):
        for column, value in enumerate(values):
            axes.text(column, row, str(value), ha="center", va="center",
                      color="white" if value > matrix.max().item() / 2 else "black")
    fig.colorbar(chart, ax=axes)
    fig.savefig(args.out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    evaluate(parser.parse_args())
