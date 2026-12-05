"""Evaluation helpers shared by all phases."""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

LABELS = ["negative", "neutral", "positive"]


def evaluate(y_true, y_pred) -> dict:
    """Accuracy, macro F1 and F1 per class."""
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
    }
    for label, score in zip(LABELS, per_class, strict=True):
        result[f"f1_{label}"] = score
    return result


def plot_confusion(y_true, y_pred, title: str, path: Path) -> None:
    """Save a confusion matrix image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=LABELS, ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
