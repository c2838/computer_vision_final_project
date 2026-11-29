"""評估 YOLO、比對 confidence 門檻，並輸出報告用圖片與案例。"""

import argparse
import csv
from dataclasses import dataclass
from hashlib import file_digest
import json
from itertools import islice
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

from PIL import Image

from model import CLASS_NAMES, load_detector, runtime_dataset
from prepare_data import draw_boxes, evenly_spaced_ids, parse_boxes, pixel_boxes

CONFIDENCES = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
MATCH_IOU = 0.50
NMS_IOU = 0.70


@dataclass(frozen=True)
class Prediction:
    class_id: int
    box: tuple
    score: float


def iou(left, right):
    """IoU 是兩個框的交集面積除以聯集面積。"""
    x1, y1, x2, y2 = left
    a1, b1, a2, b2 = right
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.0


def match_image(truth, predictions, confidence):
    """依預測信心從高到低做同類別配對，一個真實框最多只能被配對一次。"""
    remaining = set(range(len(truth)))
    errors = []
    true_positives = 0
    for item in sorted(predictions, key=lambda prediction: -prediction.score):
        if item.score < confidence:
            continue
        candidates = [(iou(item.box, box), index)
                      for index, (class_id, box) in enumerate(truth) if class_id == item.class_id]
        eligible = [(overlap, -index) for overlap, index in candidates if index in remaining]
        overlap, negative_index = max(eligible, default=(0.0, 0))
        if overlap >= MATCH_IOU:
            remaining.remove(-negative_index)
            true_positives += 1
        else:
            best_iou = max((value for value, _ in candidates), default=0.0)
            kind = "poor_localization" if 0 < best_iou < MATCH_IOU else "false_positive"
            errors.append({"kind": kind, "class": CLASS_NAMES[item.class_id],
                           "score": item.score, "same_class_iou": best_iou, "box": item.box})
    for index in sorted(remaining):
        class_id, box = truth[index]
        errors.append({"kind": "false_negative", "class": CLASS_NAMES[class_id], "box": box})
    return true_positives, errors


def at_threshold(records, confidence):
    tp = fp = fn = 0
    cases = []
    for path, truth, predictions in records:
        hits, errors = match_image(truth, predictions, confidence)
        tp += hits
        fn += sum(error["kind"] == "false_negative" for error in errors)
        fp += sum(error["kind"] != "false_negative" for error in errors)
        cases.extend({"image_id": path.stem, **error} for error in errors)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"confidence": confidence, "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}, cases


def render(path, truth, predictions, confidence, target):
    with Image.open(path) as raw:
        actual = raw.convert("RGB")
    predicted = actual.copy()
    draw_boxes(actual, [(cls, box, "") for cls, box in truth], (100, 255, 115))
    draw_boxes(predicted, [(item.class_id, item.box, f" {item.score:.2f}") for item in predictions
                           if item.score >= confidence], (255, 197, 75))
    width, height = actual.size
    canvas = Image.new("RGB", (2 * width, height + 21), (24, 24, 24))
    canvas.paste(actual, (0, 21))
    canvas.paste(predicted, (width, 21))
    from PIL import ImageDraw

    header = ImageDraw.Draw(canvas)
    header.text((5, 3), "Ground truth", fill="white")
    header.text((width + 5, 3), "Prediction", fill="white")
    canvas.save(target)


def load_image(path):
    with Image.open(path) as raw:
        return raw.convert("RGB")


def evaluate(args):
    import torch

    paths = sorted((args.data / "images" / "val").glob("*.png"))
    expected = 24 if args.smoke else 270
    if len(paths) != expected:
        raise ValueError(f"預期 {expected} 張 Validation，找到 {len(paths)} 張")
    args.out.mkdir(parents=True, exist_ok=False)
    model = load_detector(args.checkpoint.resolve(strict=True))
    inference = {"imgsz": args.imgsz, "iou": NMS_IOU, "device": args.device,
                 "batch": 1, "verbose": False}
    with runtime_dataset(args.data) as config:
        ap = model.val(data=str(config), conf=0.001, plots=False,
                       project=str(args.out.resolve()), name="ap", **inference)

    # 先解碼原圖，讓操作點的計時排除開檔與圖片解碼時間。
    decoded = [load_image(path) for path in paths]
    records = []
    for path, image in zip(paths, decoded):
        result = model.predict(image, conf=min(CONFIDENCES), **inference)[0]
        values = result.boxes.data.cpu().tolist()
        predictions = [Prediction(int(cls), (x1, y1, x2, y2), score)
                       for x1, y1, x2, y2, score, cls in values]
        label = args.data / "labels" / "val" / f"{path.stem}.txt"
        truth = pixel_boxes(parse_boxes(label.read_text(encoding="utf-8"), label), image.size)
        records.append((path, truth, predictions))

    sweep = [at_threshold(records, confidence) for confidence in CONFIDENCES]
    thresholds = [row for row, _ in sweep]
    operating_point, cases = max(sweep, key=lambda item: (item[0]["f1"], item[0]["recall"]))
    # 用選定的門檻做獨立計時。tensor 搬回 CPU 會等待裝置完成推論。
    chosen = operating_point["confidence"]
    times = []
    for image in islice(decoded, 5):
        model.predict(image, conf=chosen, **inference)[0].boxes.data.cpu()
    for image in decoded:
        start = perf_counter()
        model.predict(image, conf=chosen, **inference)[0].boxes.data.cpu()
        times.append((perf_counter() - start) * 1000)
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    metrics = {
        "checkpoint_sha256": digest, "validation_images": len(paths), "smoke": args.smoke,
        "map50": float(ap.box.map50), "ap_confidence_floor": 0.001,
        "iou_match": MATCH_IOU, "nms_iou_threshold": NMS_IOU,
        "imgsz": args.imgsz, "operating_point": operating_point,
        "inference_ms_per_image": mean(times), "batch": 1,
        "timing_scope": "preprocess, model, NMS/postprocess and CPU copy; excludes file decode",
        "device": str(model.predictor.device),
        "hardware": torch.cuda.get_device_name(model.predictor.device)
        if model.predictor.device.type == "cuda" else platform.machine(),
        "system": platform.platform(),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (args.out / "failure_candidates.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    with (args.out / "thresholds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(thresholds[0]))
        writer.writeheader()
        writer.writerows(thresholds)
    # 對照圖用固定抽樣。案例圖另挑最多六張不同影像供人工判讀。
    case_ids = list(dict.fromkeys(case["image_id"] for case in cases))[:6]
    for directory, selected in (("examples", evenly_spaced_ids(records, 10)),
                                ("failures", [row for row in records if row[0].stem in case_ids])):
        target = args.out / directory
        target.mkdir()
        for path, truth, predictions in selected:
            render(path, truth, predictions, chosen, target / path.name)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--smoke", action="store_true")
    evaluate(parser.parse_args())
