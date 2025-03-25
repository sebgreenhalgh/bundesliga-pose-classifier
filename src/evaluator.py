# Functions for evaluating model performance
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import REPORTS_DIR 
import tensorflow as tf
from itertools import cycle
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_fscore_support
)
from config import REPORTS_DIR, CLASS_NAMES



def evaluate_model(model, test_data, class_names):
    """
    Evaluates the model on test data and computes key performance metrics.
    
    :param model: Trained Keras model.
    :param test_data: Test dataset (should be a TensorFlow DataLoader or similar iterable).
    :param class_names: List of class names corresponding to the model output.
    :return: Dictionary containing evaluation metrics (accuracy, precision, recall, F1-score, confusion matrix).
    """
    y_true = []
    y_pred = []
    
    # Loop through test dataset and make predictions
    for batch in test_data:
        images, labels = batch
        predictions = model.predict(images)
        predicted_classes = np.argmax(predictions, axis=1)  # Convert probabilities to class indices
        true_classes = np.argmax(labels, axis=1)  # Convert one-hot encoded labels to class indices
        
        y_true.extend(true_classes)
        y_pred.extend(predicted_classes)
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Compute accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Compute precision, recall, and F1-score
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    # Compute confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    # Store results in a dictionary
    evaluation_results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": conf_matrix,
        "class_names": class_names
    }
    
    return evaluation_results


def compute_confusion_matrix(y_true, y_pred, class_names):
    """
    Computes and visualizes the confusion matrix.

    :param y_true: List or array of true class labels.
    :param y_pred: List or array of predicted class labels.
    :param class_names: List of class names corresponding to label indices.
    :return: Confusion matrix as a NumPy array.
    """
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Normalize by row (actual class) to get relative errors
    cm_normalized = np.nan_to_num(cm.astype('float') / cm.sum(axis=1, keepdims=True))


    # Plot the confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()

    return cm


def plot_confusion_matrix(cm, class_names):
    """
    Plots a heatmap for the given confusion matrix.

    :param cm: NumPy array representing the confusion matrix.
    :param class_names: List of class names corresponding to label indices.
    :return: None (displays the confusion matrix heatmap).
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix Heatmap")
    plt.show()
    


def compute_classification_report(y_true, y_pred, class_names):
    """
    Generates a detailed classification report including precision, recall, F1-score, and support for each class.

    :param y_true: List or array of true labels.
    :param y_pred: List or array of predicted labels.
    :param class_names: List of class names corresponding to label indices.
    :return: Formatted string of the classification report.
    """
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n🔍 Classification Report:\n")
    print(report)
    return report




def analyze_misclassified_images(test_data, y_true, y_pred, class_names, num_samples=5):
    """
    Identifies and visualizes misclassified images along with their true and predicted labels.

    :param test_data: The dataset containing image inputs.
    :param y_true: List or array of true labels.
    :param y_pred: List or array of predicted labels.
    :param class_names: List of class names corresponding to label indices.
    :param num_samples: Number of misclassified images to display (default: 5).
    :return: None (displays misclassified images)
    """
    misclassified_indices = np.where(y_true != y_pred)[0]

    if len(misclassified_indices) == 0:
        print("✅ No misclassified images found. Model performed perfectly!")
        return

    num_samples = min(num_samples, len(misclassified_indices))
    selected_indices = np.random.choice(misclassified_indices, num_samples, replace=False)

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 5))
    fig.suptitle("🔍 Misclassified Images", fontsize=16, fontweight="bold")

    for i, idx in enumerate(selected_indices):
        img, true_label, pred_label = test_data[idx], y_true[idx], y_pred[idx]
        true_label_name = class_names[true_label]
        pred_label_name = class_names[pred_label]

        if num_samples == 1:
            axes = [axes]  # Ensure we can iterate properly when only 1 image is shown

        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"❌ True: {true_label_name}\n➡️ Pred: {pred_label_name}", fontsize=12, color="red")

    plt.tight_layout()
    plt.show()

def evaluate_model_uncertainty(model, test_data, class_names, threshold=0.5):
    """
    Evaluates model uncertainty by identifying low-confidence predictions.

    :param model: Trained model to evaluate.
    :param test_data: Dataset containing images for prediction.
    :param class_names: List of class names corresponding to label indices.
    :param threshold: Confidence threshold below which predictions are considered uncertain.
    :return: Dictionary with:
        - 'uncertain_images': List of images where model confidence is low.
        - 'uncertain_labels': Corresponding predicted labels.
        - 'uncertain_confidences': Confidence scores of uncertain predictions.
    """
    # Get model predictions
    y_probs = model.predict(test_data)
    y_preds = np.argmax(y_probs, axis=1)
    y_confidences = np.max(y_probs, axis=1)  # Get max probability per sample

    # Identify uncertain predictions
    uncertain_indices = np.where(y_confidences < threshold)[0]

    if len(uncertain_indices) == 0:
        print("✅ No uncertain predictions! Model is confident in all cases.")
        return {"uncertain_images": [], "uncertain_labels": [], "uncertain_confidences": []}

    # Extract uncertain samples
    uncertain_images = test_data[uncertain_indices]
    uncertain_labels = [class_names[y_preds[idx]] for idx in uncertain_indices]
    uncertain_confidences = y_confidences[uncertain_indices]

    # Visualize top uncertain predictions
    num_samples = min(5, len(uncertain_indices))  # Show up to 5 uncertain samples
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 5))
    fig.suptitle("⚠️ Model Uncertainty Analysis", fontsize=16, fontweight="bold", color="orange")

    for i in range(num_samples):
        idx = uncertain_indices[i]
        img, label, confidence = test_data[idx], uncertain_labels[i], uncertain_confidences[i]

        if num_samples == 1:
            axes = [axes]  # Ensure iterable when displaying one image

        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"❓ Pred: {label}\n⚠️ Confidence: {confidence:.2f}", fontsize=12, color="orange")

    plt.tight_layout()
    plt.show()

    return {
        "uncertain_images": uncertain_images,
        "uncertain_labels": uncertain_labels,
        "uncertain_confidences": uncertain_confidences,
    }



def evaluate_model_on_edge_cases(model, edge_case_dataset, class_names):
    """
    Evaluates model performance on challenging edge cases such as rare poses, occlusions, and lighting variations.

    :param model: Trained model to evaluate.
    :param edge_case_dataset: Tuple (X_edge, y_edge) where X_edge contains test images and y_edge contains true labels.
    :param class_names: List of class names corresponding to label indices.
    :return: Dictionary containing:
        - 'edge_case_accuracy': Accuracy score on edge cases.
        - 'confusion_matrix': Confusion matrix for edge cases.
        - 'misclassified_samples': A subset of edge-case images where the model failed.
    """
    X_edge, y_edge = edge_case_dataset  # Unpack dataset

    # Run model inference
    y_probs = model.predict(X_edge)
    y_preds = np.argmax(y_probs, axis=1)

    # Compute accuracy
    edge_case_accuracy = accuracy_score(y_edge, y_preds)

    # Compute confusion matrix
    cm = confusion_matrix(y_edge, y_preds)

    # Identify misclassified edge cases
    misclassified_indices = np.where(y_edge != y_preds)[0]
    misclassified_samples = {
        "images": X_edge[misclassified_indices],
        "true_labels": [class_names[idx] for idx in y_edge[misclassified_indices]],
        "pred_labels": [class_names[idx] for idx in y_preds[misclassified_indices]],
    }

    # Visualizing confusion matrix
    plt.figure(figsize=(10, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix on Edge Cases")
    plt.show()

    # Print analysis summary
    print(f"🔍 Edge Case Evaluation Results:")
    print(f"✅ Accuracy on Edge Cases: {edge_case_accuracy * 100:.2f}%")
    print(f"⚠️ {len(misclassified_indices)} misclassified samples out of {len(y_edge)}")

    return {
        "edge_case_accuracy": edge_case_accuracy,
        "confusion_matrix": cm,
        "misclassified_samples": misclassified_samples,
    }



def plot_roc_curves(y_true, y_pred_probs, class_names):
    """
    Plots ROC curves for each class to measure the model’s classification performance across multiple categories.

    :param y_true: True labels (one-hot encoded).
    :param y_pred_probs: Model’s predicted probabilities for each class.
    :param class_names: List of class names corresponding to the label indices.
    :return: None (Displays the ROC curve plot).
    """
    n_classes = len(class_names)

    # Compute ROC curve and ROC area for each class
    fpr = {}  # False Positive Rate
    tpr = {}  # True Positive Rate
    roc_auc = {}  # Area Under Curve (AUC)

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_pred_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot all ROC curves
    plt.figure(figsize=(10, 8))
    colors = cycle(["blue", "red", "green", "purple", "orange", "brown", "pink", "gray", "cyan", "magenta"])

    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})")

    # Plot baseline (random guess)
    plt.plot([0, 1], [0, 1], "k--", lw=2, label="Chance (AUC = 0.50)")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("🏆 ROC Curves for Multi-Class Classification")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()




def compare_models(model_1, model_2, test_data, class_names):
    """
    Compares the performance of two models on the same test dataset.

    :param model_1: First trained model.
    :param model_2: Second trained model.
    :param test_data: Test dataset (image inputs & true labels).
    :param class_names: List of class names corresponding to the label indices.
    :return: Dictionary containing accuracy, precision, recall, and F1-score comparisons.
    """

    # Extract test images and labels
    x_test, y_true = test_data

    # Get model predictions (as class indices)
    y_pred_1 = np.argmax(model_1.predict(x_test), axis=1)
    y_pred_2 = np.argmax(model_2.predict(x_test), axis=1)

    y_true = np.argmax(y_true, axis=1)  # Convert one-hot to class indices

    # Compute evaluation metrics
    metrics = ["accuracy", "precision", "recall", "f1-score"]
    results = {}

    for metric in metrics:
        if metric == "accuracy":
            score_1 = accuracy_score(y_true, y_pred_1)
            score_2 = accuracy_score(y_true, y_pred_2)
        elif metric == "precision":
            score_1 = precision_score(y_true, y_pred_1, average="weighted", zero_division=0)
            score_2 = precision_score(y_true, y_pred_2, average="weighted", zero_division=0)
        elif metric == "recall":
            score_1 = recall_score(y_true, y_pred_1, average="weighted", zero_division=0)
            score_2 = recall_score(y_true, y_pred_2, average="weighted", zero_division=0)
        elif metric == "f1-score":
            score_1 = f1_score(y_true, y_pred_1, average="weighted", zero_division=0)
            score_2 = f1_score(y_true, y_pred_2, average="weighted", zero_division=0)

        results[metric] = {"Model 1": round(score_1, 4), "Model 2": round(score_2, 4)}

    # Visualizing the comparison using a bar plot
    plt.figure(figsize=(10, 6))
    metrics_labels = list(results.keys())
    scores_1 = [results[m]["Model 1"] for m in metrics_labels]
    scores_2 = [results[m]["Model 2"] for m in metrics_labels]

    x = np.arange(len(metrics_labels))
    width = 0.3

    plt.bar(x - width/2, scores_1, width, label="Model 1", color="blue")
    plt.bar(x + width/2, scores_2, width, label="Model 2", color="red")

    plt.xticks(x, metrics_labels)
    plt.ylabel("Score")
    plt.title("🏆 Model Performance Comparison")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.show()

    return results



def generate_evaluation_report(metrics_dict, output_path=os.path.join(REPORTS_DIR, "evaluation_report")):

    """
    Saves the evaluation results (accuracy, confusion matrix, classification report, sample errors, etc.)
    into a structured .txt and .csv file for easy review.

    :param metrics_dict: Dictionary containing all evaluation results.
    :param output_path: Path where the evaluation report will be saved (without extension).
    """

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Convert dictionary to JSON format (pretty-printed)
    report_txt_path = f"{output_path}.txt"
    with open(report_txt_path, "w") as f:
        json.dump(metrics_dict, f, indent=4)
    
    print(f"📄 Evaluation report saved as text: {report_txt_path}")

    # Convert dictionary to DataFrame for CSV export
    flat_metrics = {}
    for key, value in metrics_dict.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat_metrics[f"{key}_{sub_key}"] = sub_value
        else:
            flat_metrics[key] = value

    df = pd.DataFrame([flat_metrics])  # Convert dictionary to single-row DataFrame
    report_csv_path = f"{output_path}.csv"
    df.to_csv(report_csv_path, index=False)

    print(f"📊 Evaluation report saved as CSV: {report_csv_path}")
