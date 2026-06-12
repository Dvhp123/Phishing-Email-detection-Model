"""
evaluate_model.py
Generates evaluation plots: confusion matrix, ROC curve, feature importance.
Saves figures to models/plots/.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PLOTS_DIR  = os.path.join(MODELS_DIR, "plots")
RESULTS_PATH = os.path.join(MODELS_DIR, "training_results.json")

# ─────────────────────────────── Style ───────────────────────────────
BG     = "#0d1117"
CARD   = "#161b22"
ACCENT = "#58a6ff"
GREEN  = "#3fb950"
RED    = "#f85149"
ORANGE = "#d29922"
TEXT   = "#e6edf3"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    CARD,
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   TEXT,
    "xtick.color":       TEXT,
    "ytick.color":       TEXT,
    "text.color":        TEXT,
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "figure.dpi":        120,
})


def plot_confusion_matrix(y_test, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(BG)

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Safe", "Phishing"],
        yticklabels=["Safe", "Phishing"],
        linewidths=1, linecolor="#30363d",
        annot_kws={"size": 18, "weight": "bold", "color": TEXT},
        ax=ax,
    )

    tn, fp, fn, tp = cm.ravel()
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=15, color=TEXT)

    # Metrics annotation
    accuracy  = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    stats = f"Accuracy: {accuracy:.2%}   Precision: {precision:.2%}   Recall: {recall:.2%}   F1: {f1:.2%}"
    fig.text(0.5, 0.01, stats, ha="center", fontsize=10, color=ACCENT)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    print(f"[OK] Saved confusion matrix -> {path}")
    plt.close()
    return path


def plot_roc_curve(y_test, y_prob, model_name="Best Model"):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(BG)

    ax.plot(fpr, tpr, color=ACCENT, lw=2.5,
            label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT)
    ax.plot([0, 1], [0, 1], color="#30363d", lw=1.5, linestyle="--", label="Random Classifier")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title(f"ROC Curve - {model_name}", fontsize=15, fontweight="bold", pad=15)
    ax.legend(loc="lower right", fontsize=11, facecolor=CARD, edgecolor="#30363d")
    ax.grid(True)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_curve.png")
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    print(f"[OK] Saved ROC curve -> {path}")
    plt.close()
    return path


def plot_model_comparison(results: dict):
    models = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    x = np.arange(len(models))
    width = 0.15
    colors = [ACCENT, GREEN, ORANGE, RED, "#a371f7"]

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor(BG)

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=color, alpha=0.88, edgecolor="#30363d")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Model Comparison - All Classifiers", fontsize=15, fontweight="bold", pad=15)
    ax.legend(fontsize=10, facecolor=CARD, edgecolor="#30363d", loc="upper right")
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_comparison.png")
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    print(f"[OK] Saved model comparison -> {path}")
    plt.close()
    return path


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    if not os.path.exists(RESULTS_PATH):
        print(f"[!] training_results.json not found at {RESULTS_PATH}")
        print("    Please run src/train_model.py first.")
        return

    with open(RESULTS_PATH) as f:
        data = json.load(f)

    y_test = np.array(data["y_test"])
    y_pred = np.array(data["y_pred"])
    y_prob = np.array(data["y_prob"])
    best_model = data["best_model"]
    results = data["results"]

    print(f"\n[*] Generating evaluation plots for best model: {best_model}")

    plot_confusion_matrix(y_test, y_pred, title=f"Confusion Matrix - {best_model}")
    plot_roc_curve(y_test, y_prob, model_name=best_model)
    plot_model_comparison(results)

    print(f"\n[OK] All plots saved to: {PLOTS_DIR}")
    print("[OK] Evaluation complete!\n")


if __name__ == "__main__":
    main()
