"""Reproduce Stage 1 traditional and four CNN experiments."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from .data import CLASS_ORDER, MEAN, STD, ClassificationData, discover_split
from .metrics import classification_metrics
from .model import ScratchCNN

EXPERIMENTS = {
    "S1-E1": (False, False),
    "S1-E2": (True, False),
    "S1-E3": (False, True),
    "S1-E4": (True, True),
}
SEED = 42


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def better_checkpoint(score: float, epoch: int, best_score: float, best_epoch: int) -> bool:
    return score > best_score or (score == best_score and epoch < best_epoch)


def save_checkpoint(path: Path, model: ScratchCNN, run_id: str, epoch: int,
                    macro_f1: float, dropout: bool, augment: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "run_id": run_id, "epoch": epoch,
        "macro_f1": macro_f1, "dropout": dropout, "augment": augment,
        "class_order": list(CLASS_ORDER), "normalization_mean": list(MEAN),
        "normalization_std": list(STD), "input_size": [200, 200], "seed": SEED,
    }, path)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _image_matrix(samples):
    vectors = []
    labels = []
    for path, label in samples:
        with Image.open(path) as image:
            resized = image.convert("L").resize((64, 64))
            vectors.append(np.asarray(resized, dtype=np.float32).reshape(-1) / 255.0)
        labels.append(label)
    return np.stack(vectors), labels


def run_traditional(data_root: Path, output_root: Path) -> dict:
    import joblib

    seed_everything()
    train = discover_split(data_root, "train")
    validation = discover_split(data_root, "validation")
    x_train, y_train = _image_matrix(train)
    x_val, y_val = _image_matrix(validation)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=100, svd_solver="randomized", random_state=SEED)),
        ("svm", SVC(C=10, kernel="rbf", gamma="scale")),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_val).tolist()
    metrics = classification_metrics(y_val, predictions)
    folder = output_root / "S1-T"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "pca_svm.joblib")
    save_json(folder / "config.json", {
        "run_id": "S1-T", "method": "PCA + RBF SVM", "resize": [64, 64],
        "scaler": "StandardScaler fitted on train", "pca_components": 100,
        "pca_solver": "randomized", "svm_C": 10, "svm_kernel": "rbf",
        "svm_gamma": "scale", "seed": SEED,
    })
    save_json(folder / "metrics.json", metrics)
    save_json(folder / "predictions.json", [
        {"image_id": path.stem, "true": int(y), "pred": int(p)}
        for (path, _), y, p in zip(validation, y_val, predictions)
    ])
    return metrics


@torch.no_grad()
def validate(model: ScratchCNN, loader: DataLoader, device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    y_true, y_pred = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += float(criterion(logits, labels).item())
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    metrics = classification_metrics(y_true, y_pred)
    return total_loss / len(y_true), metrics, y_true, y_pred


def run_cnn(data_root: Path, output_root: Path, run_id: str, epochs: int = 20,
            batch_size: int = 32, learning_rate: float = 0.001) -> dict:
    if run_id not in EXPERIMENTS:
        raise ValueError(f"Unknown run_id: {run_id}")
    dropout, augment = EXPERIMENTS[run_id]
    seed_everything()
    device = select_device()
    train_data = ClassificationData(data_root, "train", augment=augment)
    val_data = ClassificationData(data_root, "validation", augment=False)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = ScratchCNN(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0)
    criterion = nn.CrossEntropyLoss()
    folder = output_root / run_id
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id, "dropout": dropout, "dropout_p": 0.3 if dropout else 0,
        "augmentation": augment,
        "augmentation_settings": {"horizontal_flip_p": 0.5, "vertical_flip_p": 0.5,
                                  "rotation_degrees": 10} if augment else None,
        "input_size": [200, 200], "normalization_mean": list(MEAN),
        "normalization_std": list(STD), "seed": SEED, "batch_size": batch_size,
        "epochs": epochs, "optimizer": "Adam", "learning_rate": learning_rate,
        "weight_decay": 0, "selection": "highest validation Macro F1; earlier epoch on tie",
        "train_count": len(train_data), "validation_count": len(val_data),
        "device": str(device), "torch_version": torch.__version__,
    }
    save_json(folder / "config.json", config)
    history = []
    best_f1, best_epoch = -1.0, -1
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_true, train_pred = [], []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {run_id}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            train_true.extend(labels.cpu().tolist())
            train_pred.extend(logits.argmax(1).detach().cpu().tolist())
        val_loss, val_metrics, y_true, y_pred = validate(model, val_loader, device)
        train_metrics = classification_metrics(train_true, train_pred)
        history.append({"epoch": epoch, "train_loss": train_loss_sum / len(train_data),
                        "validation_loss": val_loss, "train_macro_f1": train_metrics["macro_f1"],
                        "validation_macro_f1": val_metrics["macro_f1"],
                        "train_accuracy": train_metrics["accuracy"],
                        "validation_accuracy": val_metrics["accuracy"]})
        if better_checkpoint(val_metrics["macro_f1"], epoch, best_f1, best_epoch):
            best_f1, best_epoch = val_metrics["macro_f1"], epoch
            save_checkpoint(folder / "best.pth", model, run_id, epoch, best_f1, dropout, augment)
            save_json(folder / "metrics.json", val_metrics)
            save_json(folder / "predictions.json", [
                {"image_id": path.stem, "true": int(y), "pred": int(p)}
                for (path, _), y, p in zip(val_data.samples, y_true, y_pred)
            ])
        save_json(folder / "history.json", history)
        print(f"{run_id} epoch {epoch:02d}/{epochs} train_loss={history[-1]['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}", flush=True)
    save_json(folder / "selection.json", {"best_epoch": best_epoch, "best_macro_f1": best_f1})
    return json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


def finalize(output_root: Path, team_id: str = "Team08"):
    from .evaluate import evaluate_checkpoint
    scores = {run_id: json.loads((output_root / run_id / "metrics.json").read_text(encoding="utf-8"))
              for run_id in EXPERIMENTS}
    winner = max(("S1-E2", "S1-E3", "S1-E4"), key=lambda run: scores[run]["macro_f1"])
    source = output_root / winner / "best.pth"
    final_path = output_root.parent / "stage1_model.pth"
    shutil.copy2(source, final_path)
    metadata = torch.load(final_path, map_location="cpu", weights_only=True)
    config = {
        "team_id": team_id, "stage": 1, "model_name": "ScratchCNN",
        "input_size": [200, 200], "class_order": list(CLASS_ORDER),
        "normalization_mean": list(MEAN), "normalization_std": list(STD),
        "seed": SEED, "improvement_methods": {
            "dropout": {"enabled": metadata["dropout"], "p": 0.3 if metadata["dropout"] else 0,
                        "position": "between 128-unit hidden layer and output layer"},
            "data_augmentation": {"enabled": metadata["augment"],
                "horizontal_flip_p": 0.5 if metadata["augment"] else 0,
                "vertical_flip_p": 0.5 if metadata["augment"] else 0,
                "rotation_degrees": 10 if metadata["augment"] else 0},
        },
        "checkpoint_file": "stage1_model.pth", "run_id": winner,
        "selected_epoch": metadata["epoch"], "selection": "best validation Macro F1 among E2-E4",
    }
    save_json(output_root.parent / "config.json", config)
    return winner, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--run", choices=["all", "S1-T", *EXPERIMENTS], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.run in ("all", "S1-T"):
        print("Running S1-T", flush=True)
        run_traditional(args.data_root, args.output_root)
    for run_id in EXPERIMENTS:
        if args.run in ("all", run_id):
            run_cnn(args.data_root, args.output_root, run_id, epochs=args.epochs)
    if args.run == "all":
        winner, _ = finalize(args.output_root)
        print(f"Selected {winner}", flush=True)


if __name__ == "__main__":
    main()
