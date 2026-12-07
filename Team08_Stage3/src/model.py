"""Stage 3 共用類別順序與 YOLO 模型入口。"""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

CLASS_NAMES = (
    "crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches",
)
WEIGHTS = "yolo11n.pt"
PRETRAINED_SOURCE = "Ultralytics YOLO11n COCO (https://docs.ultralytics.com/models/yolo11/)"


def load_detector(weights):
    # 延後匯入，讓資料準備階段只需要 Pillow。
    from ultralytics import YOLO

    return YOLO(str(weights), task="detect")


def dataset_yaml(root="."):
    """使用固定目錄結構，內容可作為 YAML 讀取。"""
    import json

    return json.dumps({
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": list(CLASS_NAMES),
    }, indent=2)


@contextmanager
def runtime_dataset(root):
    """Ultralytics 需要可解析的資料根目錄。絕對路徑只寫入暫存設定。"""
    root = Path(root).resolve(strict=True)
    for folder in ("images/train", "images/val", "labels/train", "labels/val"):
        if not (root / folder).is_dir():
            raise ValueError(f"缺少資料目錄 {root / folder}")
    with TemporaryDirectory(prefix="factoryvision-yolo-") as temporary:
        config = Path(temporary) / "data.yaml"
        config.write_text(dataset_yaml(root), encoding="utf-8")
        yield config
