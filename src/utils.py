"""
src/utils.py
------------
Reusable helper functions shared by both models.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_model(y_true, y_pred, y_proba=None, model_name="Model"):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    print(f"\n{'='*50}")
    print(f"  📊  {model_name} — Evaluation Report")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    if auc:
        print(f"  ROC-AUC   : {auc:.4f}")
    print(f"{'='*50}")
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["No Disease", "Disease"]))

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "roc_auc": auc}


def plot_confusion_matrix(y_true, y_pred, model_name="Model", save=True):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, f"{model_name.replace(' ', '_')}_confusion_matrix.png")
        plt.savefig(path, dpi=150)
        print(f"  💾 Saved → {path}")
    plt.show()


def plot_roc_curve(y_true, y_proba, model_name="Model", save=True):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} — ROC Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, f"{model_name.replace(' ', '_')}_roc_curve.png")
        plt.savefig(path, dpi=150)
        print(f"  💾 Saved → {path}")
    plt.show()


def plot_model_comparison(metrics_dict: dict, save=True):
    model_names = list(metrics_dict.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2E86AB", "#E84855"]

    for i, (name, metrics) in enumerate(metrics_dict.items()):
        vals = [metrics.get(k, 0) for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name, color=colors[i], alpha=0.85)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title("🏆 Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([m.upper() for m in metric_keys])
    ax.set_ylim(0, 1.1)
    ax.legend()
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "model_comparison.png")
        plt.savefig(path, dpi=150)
        print(f"  💾 Saved → {path}")
    plt.show()