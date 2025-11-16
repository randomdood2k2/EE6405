import json
import os
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    """
    y_prob: [N, 2] softmax probabilities for classes [0,1].
    """
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    micro_f1 = f1_score(y_true, y_pred, average="micro")
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    p_cls, r_cls, f_cls, _ = per_class

    # Use class-1 prob for ROC/PR
    pos_scores = y_prob[:, 1]

    try:
        roc_auc = roc_auc_score(y_true, pos_scores)
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = average_precision_score(y_true, pos_scores)
    except ValueError:
        pr_auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "per_class_precision": {
            "non_sarcastic": float(p_cls[0]),
            "sarcastic": float(p_cls[1]),
        },
        "per_class_recall": {
            "non_sarcastic": float(r_cls[0]),
            "sarcastic": float(r_cls[1]),
        },
        "per_class_f1": {
            "non_sarcastic": float(f_cls[0]),
            "sarcastic": float(f_cls[1]),
        },
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": cm.tolist(),
    }


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def evaluate_and_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: str,
    prefix: str = "test",
) -> Dict:
    """
    Compute metrics and save standard diagnostic plots.
    """
    _ensure_dir(out_dir)
    m = compute_metrics(y_true, y_prob)

    y_pred = np.argmax(y_prob, axis=1)
    pos_scores = y_prob[:, 1]

    # ROC curve
    try:
        fpr, tpr, _ = roc_curve(y_true, pos_scores)
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title("ROC curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_roc.png"))
        plt.close()
    except ValueError:
        pass

    # PR curve
    try:
        prec, rec, _ = precision_recall_curve(y_true, pos_scores)
        plt.figure()
        plt.plot(rec, prec)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_pr.png"))
        plt.close()
    except ValueError:
        pass

    # Confusion matrix (raw)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.xticks([0, 1], ["Non-sarcastic", "Sarcastic"])
    plt.yticks([0, 1], ["Non-sarcastic", "Sarcastic"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_cm.png"))
    plt.close()

    # Calibration curve
    try:
        frac_pos, mean_pred = calibration_curve(
            y_true, pos_scores, n_bins=10, strategy="quantile"
        )
        plt.figure()
        plt.plot(mean_pred, frac_pos, marker="o")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("Predicted probability")
        plt.ylabel("Fraction of positives")
        plt.title("Calibration curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_calibration.png"))
        plt.close()
    except ValueError:
        pass

    # Score histogram
    plt.figure()
    plt.hist(pos_scores, bins=20)
    plt.xlabel("P(sarcastic)")
    plt.ylabel("Count")
    plt.title("Score distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_score_hist.png"))
    plt.close()

    # Save metrics json
    with open(os.path.join(out_dir, f"{prefix}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

    return m
