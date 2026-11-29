"""把已人工複核的報告與正式模型打包。"""

import argparse
from hashlib import file_digest
import importlib.metadata
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


def package(args):
    if not re.fullmatch(r"[0-9]{2}", args.team):
        raise ValueError("組號須為兩位 ASCII 數字，例如 03")
    training = json.loads((args.train / "training.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.evaluation / "metrics.json").read_text(encoding="utf-8"))
    checkpoint = args.train / "stage3_model.pt"
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if (training["smoke"] or metrics["smoke"] or metrics["validation_images"] != 270
            or metrics["checkpoint_sha256"] != digest or metrics["imgsz"] != training["settings"]["imgsz"]):
        raise ValueError("須使用正式訓練與完整 Validation，且模型和輸入尺寸須一致")
    with args.report.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("報告須為完成的 PDF")
    team_id = f"Team{args.team}"
    folder = f"{team_id}_Stage3"
    config = {
        "team_id": team_id, "stage": 3, "detector": training["detector"],
        "pretrained_source": training["pretrained_source"],
        "input_size": metrics["imgsz"], "class_order": list(CLASS_NAMES),
        "confidence_threshold": metrics["operating_point"]["confidence"],
        "nms_iou_threshold": metrics["nms_iou_threshold"], "bbox_format": "xyxy_pixel",
        "seed": training["settings"]["seed"], "checkpoint_file": "stage3_model.pt",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / f"{folder}.zip"
    if destination.exists():
        raise FileExistsError(destination)
    with NamedTemporaryFile(dir=args.out, suffix=".zip") as temporary:
        with ZipFile(temporary.name, "w", ZIP_DEFLATED) as archive:
            for name in ("model.py", "prepare_data.py", "train.py", "evaluate.py", "package.py"):
                archive.write(ROOT / "src" / name, f"{folder}/src/{name}")
            archive.write(checkpoint, f"{folder}/stage3_model.pt")
            archive.write(args.report, f"{folder}/stage3_report.pdf")
            archive.writestr(f"{folder}/config.json", json.dumps(config, indent=2) + "\n")
            readme = (ROOT / "README.md").read_text(encoding="utf-8")
            readme += f"\n## 本次正式提交\n\nPython {training['python']}。\n\n"
            readme += "\n".join(f"- {key} = {value}" for key, value in training["settings"].items())
            readme += f"\n- checkpoint = stage3_model.pt\n- pretrained = {training['pretrained_source']}\n"
            readme += f"- confidence = {config['confidence_threshold']}\n- NMS IoU = {config['nms_iou_threshold']}\n"
            archive.writestr(f"{folder}/README.md", readme)
            packages = {**training["versions"], "Pillow": importlib.metadata.version("Pillow")}
            archive.writestr(f"{folder}/requirements.txt",
                             "".join(f"{key}=={version}\n" for key, version in packages.items()))
        if Path(temporary.name).stat().st_size > 1_000_000_000:
            raise ValueError("ZIP 超過 1 GB")
        # 硬連結一次發佈已完成的 ZIP，遇到同名檔時保留原檔。
        import os

        os.link(temporary.name, destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    package(parser.parse_args())
