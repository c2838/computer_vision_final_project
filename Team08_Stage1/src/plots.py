"""Rebuild Stage 1 evidence figures from saved experiment outputs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_ORDER

plt.rcParams["font.family"] = "Times New Roman"


def make_figures(results_root: Path):
    for run_id in ("S1-T", "S1-E1", "S1-E2", "S1-E3", "S1-E4"):
        folder = results_root / run_id
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        matrix = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(7.6, 6.2))
        image = ax.imshow(matrix, cmap="Blues")
        for row in range(6):
            for column in range(6):
                value = matrix[row, column]
                ax.text(column, row, str(value), ha="center", va="center",
                        color="white" if value > matrix.max() / 2 else "black")
        ax.set_xticks(range(6), CLASS_ORDER, rotation=45, ha="right")
        ax.set_yticks(range(6), CLASS_ORDER)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{run_id} | Public Validation (n=270)")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(folder / "confusion_matrix.png", dpi=170)
        plt.close(fig)
        if run_id == "S1-T":
            continue
        history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        epochs = [row["epoch"] for row in history]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        for ax, train_key, val_key, title in (
            (axes[0], "train_loss", "validation_loss", "Cross-entropy loss"),
            (axes[1], "train_macro_f1", "validation_macro_f1", "Macro F1"),
        ):
            ax.plot(epochs, [row[train_key] for row in history], label="Train")
            ax.plot(epochs, [row[val_key] for row in history], label="Public Validation")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle(f"{run_id} | Training and validation curves")
        fig.tight_layout()
        fig.savefig(folder / "curves.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    make_figures(Path("results"))
