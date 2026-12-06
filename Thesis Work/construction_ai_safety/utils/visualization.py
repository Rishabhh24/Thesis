"""
============================================================
 visualization.py - Training Plots & Visual Analytics
 AI Construction Site Safety System
============================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import config


def plot_training_history(history, model_name, save_dir=config.REPORT_DIR):
    """
    Plot training & validation accuracy/loss curves.

    Args:
        history: Keras History object
        model_name: Name for the plot title
        save_dir: Directory to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training History — {model_name}", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"training_{model_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Training plot saved: {path}")
    return path


def plot_confusion_matrix(y_true, y_pred, class_names, model_name, save_dir=config.REPORT_DIR):
    """
    Plot and save a confusion matrix.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        model_name: Name for the plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")

    plt.tight_layout()
    path = os.path.join(save_dir, f"cm_{model_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Confusion matrix saved: {path}")
    return path


def plot_roc_curve(y_true, y_scores, model_name, save_dir=config.REPORT_DIR):
    """Plot ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"roc_{model_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ ROC curve saved: {path}")
    return path


def plot_incident_charts(summary, save_dir=config.REPORT_DIR):
    """
    Generate charts from the incident summary for the shift report.
    Returns dict of chart paths.
    """
    charts = {}

    # ── 1. Severity Distribution Pie Chart ──
    sev = summary.get("severity_counts", {})
    if sev:
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {"LOW": "#4CAF50", "MEDIUM": "#FF9800", "HIGH": "#F44336", "CRITICAL": "#9C27B0"}
        labels = list(sev.keys())
        sizes = list(sev.values())
        clrs = [colors.get(l, "#999") for l in labels]
        ax.pie(sizes, labels=labels, colors=clrs, autopct="%1.1f%%", startangle=90,
               textprops={"fontsize": 10})
        ax.set_title("Incidents by Severity", fontsize=12, fontweight="bold")
        path = os.path.join(save_dir, "chart_severity.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["severity"] = path

    # ── 2. Hazard Type Bar Chart ──
    htc = summary.get("hazard_type_counts", {})
    if htc:
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(list(htc.keys()), list(htc.values()), color="#1976D2")
        ax.set_xlabel("Number of Incidents")
        ax.set_title("Incidents by Hazard Type", fontsize=12, fontweight="bold")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.2, bar.get_y() + bar.get_height() / 2, str(int(w)),
                    va="center", fontsize=10)
        plt.tight_layout()
        path = os.path.join(save_dir, "chart_hazard_types.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["hazard_types"] = path

    # ── 3. Zone Distribution ──
    zc = summary.get("zone_counts", {})
    if zc:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(list(zc.keys()), list(zc.values()), color="#E65100")
        ax.set_ylabel("Incidents")
        ax.set_title("Incidents by Zone", fontsize=12, fontweight="bold")
        plt.xticks(rotation=30, ha="right", fontsize=9)
        plt.tight_layout()
        path = os.path.join(save_dir, "chart_zones.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["zones"] = path

    # ── 4. Hourly Distribution ──
    hourly = summary.get("hourly_distribution", {})
    if hourly:
        fig, ax = plt.subplots(figsize=(8, 4))
        hours = sorted(hourly.keys())
        counts = [hourly[h] for h in hours]
        ax.bar([f"{h}:00" for h in hours], counts, color="#00796B")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Incidents")
        ax.set_title("Incident Distribution by Hour", fontsize=12, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(save_dir, "chart_hourly.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["hourly"] = path

    # ── 5. Ground vs Drone Detection Source ──
    ground = summary.get("ground_detections", 0)
    drone = summary.get("drone_detections", 0)
    if ground or drone:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["Ground Cameras", "Drone Aerial"], [ground, drone],
               color=["#1565C0", "#F57C00"])
        ax.set_ylabel("Hazards Detected")
        ax.set_title("Detection Source Comparison", fontsize=12, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(save_dir, "chart_source.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["source"] = path

    print(f"  ✓ Generated {len(charts)} report charts")
    return charts
