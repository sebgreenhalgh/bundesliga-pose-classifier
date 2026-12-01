"""Metrics for a single pass over labeled batches, in the checkpoint's class order."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def compute_confusion_matrix(y_true, y_pred, class_names):
    return confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))


def compute_classification_report(y_true, y_pred, class_names):
    return classification_report(y_true, y_pred, labels=np.arange(len(class_names)),
                                 target_names=list(class_names), zero_division=0, output_dict=True)


def evaluate_model(model, test_data, class_names):
    actual, predicted = [], []
    for images, labels in test_data:
        probs = np.asarray(model(images, training=False))
        labels = np.asarray(labels)
        if probs.shape != labels.shape or probs.ndim != 2 or probs.shape[1] != len(class_names):
            raise ValueError(f"Model scores {probs.shape} and one-hot labels {labels.shape} must align with the class map.")
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite model prediction.")
        actual.extend(labels.argmax(axis=1))
        predicted.extend(probs.argmax(axis=1))
    if not actual:
        raise ValueError("No validation samples to evaluate.")
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, average="weighted", zero_division=0)
    return {
        "samples": len(actual), "class_names": list(class_names), "accuracy": float(accuracy_score(actual, predicted)),
        "precision_weighted": float(precision), "recall_weighted": float(recall), "f1_weighted": float(f1),
        "confusion_matrix": compute_confusion_matrix(actual, predicted, class_names).tolist(),
        "classification_report": compute_classification_report(actual, predicted, class_names),
    }


def plot_confusion_matrix(cm, class_names, output):
    """Save confusion counts. Rows are true classes and columns are predicted classes."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 9), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(cm, cmap="Blues", vmin=0)
    ticks = range(len(class_names))
    ax.set_xticks(ticks, labels=class_names, rotation=90)
    ax.set_yticks(ticks, labels=class_names)
    ax.set(xlabel="Predicted pose", ylabel="True pose", title="Pose classification on the evaluation set")
    fig.colorbar(image, ax=ax, label="Photographs")
    for row, col in zip(*np.nonzero(cm)):
        ax.text(col, row, str(cm[row][col]), ha="center", va="center",
                color="white" if cm[row][col] > np.max(cm) / 2 else "black")
    fig.savefig(output, dpi=150)
