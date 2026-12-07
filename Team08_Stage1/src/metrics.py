"""Six-class validation metrics with a fixed class order."""

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true, y_pred) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("Ground truth and predictions must have the same length")
    if not y_true:
        raise ValueError("Cannot score an empty split")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(6)), average="macro", zero_division=0
    )
    return {
        "samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(6))).tolist(),
    }
