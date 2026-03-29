"""
Stage 4: Evaluation
Outputs: metrics.json, confusion_matrix.png, roc_curve.png
"""

import argparse
import json
import logging
import os
import pickle
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, roc_curve, ConfusionMatrixDisplay,
)


def get_logger(name, log_level="INFO"):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(name)


def evaluate(config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = get_logger("EVALUATE", config["base"]["log_level"])

    test_path = config["preprocess"]["test_path"]
    model_path = config["train"]["model_path"]
    target = config["preprocess"]["target_column"]
    model_type = config["train"]["model_type"]
    metrics_path = config["evaluate"]["metrics_path"]
    cm_path = config["evaluate"]["confusion_matrix_path"]
    roc_path = config["evaluate"]["roc_curve_path"]

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_type": model_type,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "f1_score":  round(f1_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
    }
    logger.info(f"Metrics: {metrics}")

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {metrics_path}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Did not survive", "Survived"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_type.replace('_', ' ').title()}")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()
    logger.info(f"Confusion matrix → {cm_path}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_type.replace('_', ' ').title()}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(roc_path)
    plt.close()
    logger.info(f"ROC curve → {roc_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate(args.config)
