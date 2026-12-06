"""從助教 ZIP 建立 YOLO 工作副本，並畫出抽樣標註。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageDraw

from model import CLASS_NAMES, dataset_yaml

SPLITS = {"train": ("train", 1260, 32), "validation": ("val", 270, 24)}
ROUNDING_TOLERANCE = 1e-7


def parse_boxes(text, filename):
    """把 YOLO 的中心與寬高換算成相對座標的左上與右下角。"""
    boxes = []
    for number, row in enumerate(text.splitlines(), 1):
        if not row.strip():
            continue
        try:
            class_id, center_x, center_y, width, height = row.split()
            class_id = int(class_id)
            center_x, center_y, width, height = map(float, (center_x, center_y, width, height))
        except ValueError as error:
            raise ValueError(f"{filename}:{number} 應有一個整數類別和四個數值") from error
        coords = (center_x - width / 2, center_y - height / 2,
                  center_x + width / 2, center_y + height / 2)
        if (class_id not in range(len(CLASS_NAMES)) or width <= 0 or height <= 0
                or not all(math.isfinite(value) and -ROUNDING_TOLERANCE <= value <= 1 + ROUNDING_TOLERANCE
                           for value in coords)):
            raise ValueError(f"{filename}:{number} 類別或座標超出範圍")
        boxes.append((class_id, tuple(max(0.0, min(1.0, value)) for value in coords)))
    return boxes


def pixel_boxes(boxes, size):
    width, height = size
    return [(class_id, (x1 * width, y1 * height, x2 * width, y2 * height))
            for class_id, (x1, y1, x2, y2) in boxes]


def draw_boxes(image, boxes, color):
    drawing = ImageDraw.Draw(image)
    for class_id, (x1, y1, x2, y2), caption in boxes:
        drawing.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{CLASS_NAMES[class_id]}{caption}"
        bounds = drawing.textbbox((0, 0), label)
        top = max(0, y1 - 14)
        drawing.rectangle((x1, top, x1 + bounds[2] + 4, top + 14), fill=(15, 15, 15))
        drawing.text((x1 + 2, top), label, fill=color)


def list_members(archive, prefix, suffix):
    members = [name for name in archive.namelist()
               if name.startswith(prefix) and PurePosixPath(name).parent.as_posix() == prefix.rstrip("/")
               and name.endswith(suffix)]
    by_id = {PurePosixPath(name).stem: name for name in members}
    if len(by_id) != len(members):
        raise ValueError(f"{prefix} 有重複檔名")
    return by_id


def evenly_spaced_ids(image_ids, count):
    # 檔名依類別分段，因此跨整個序列取樣比只取前幾張更容易看到多種類別。
    return [image_ids[index * len(image_ids) // count] for index in range(count)]


def prepare(zip_path, output, smoke):
    if output.exists():
        raise FileExistsError(f"{output} 已存在，請指定新的輸出目錄")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as archive, TemporaryDirectory(dir=output.parent) as temporary:
        target = Path(temporary) / "dataset"
        summary = {}
        for original_split, (split, expected, sample_count) in SPLITS.items():
            prefix = f"STUDENT_PUBLIC/detection/{original_split}/"
            images = list_members(archive, prefix + "images/", ".png")
            labels = list_members(archive, prefix + "labels_yolo/", ".txt")
            if len(images) != expected or images.keys() != labels.keys():
                raise ValueError(f"{original_split} 須有 {expected} 組同名影像與標註")
            image_ids = sorted(images)
            texts = {key: archive.read(labels[key]).decode("utf-8-sig") for key in image_ids}
            boxes = {key: parse_boxes(text, labels[key]) for key, text in texts.items()}
            selected = evenly_spaced_ids(image_ids, sample_count) if smoke else image_ids
            preview_ids = set(evenly_spaced_ids(selected, 3))
            for folder in ("images", "labels", "annotation_previews"):
                (target / folder / split).mkdir(parents=True)
            for key in selected:
                image_path = target / "images" / split / f"{key}.png"
                image_path.write_bytes(archive.read(images[key]))
                (target / "labels" / split / f"{key}.txt").write_text(texts[key], encoding="utf-8")
                if key in preview_ids:
                    with Image.open(image_path) as raw:
                        preview = raw.convert("RGB")
                    draw_boxes(preview, [(cls, coords, "") for cls, coords in pixel_boxes(boxes[key], preview.size)],
                               (100, 255, 115))
                    preview.save(target / "annotation_previews" / split / f"{key}.png")
            counts = Counter(class_id for key in selected for class_id, _ in boxes[key])
            summary[split] = {
                "zip_image_count": len(images), "prepared_image_count": len(selected),
                "boxes_by_class": {name: counts[index] for index, name in enumerate(CLASS_NAMES)},
                "empty_labels": sum(not boxes[key] for key in selected),
                "preview_images": sorted(preview_ids),
            }
        (target / "data.yaml").write_text(dataset_yaml() + "\n", encoding="utf-8")
        (target / "data_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        target.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="保留 32 張 Train 和 24 張 Validation")
    args = parser.parse_args()
    prepare(args.zip, args.out, args.smoke)
