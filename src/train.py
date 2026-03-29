"""
Stage 3: Model Training
Supports two models switchable via params.yaml → train.model_type:
  - random_forest
  - logistic_regression
"""

import argparse
import logging
import os
import pickle
import yaml
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def get_logger(name, log_level="INFO"):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(name)


def train(config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = get_logger("TRAIN", config["base"]["log_level"])

    train_path = config["preprocess"]["train_path"]
    model_path = config["train"]["model_path"]
    model_type = config["train"]["model_type"]
    target = config["preprocess"]["target_column"]
    random_state = config["base"]["random_state"]

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    logger.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    logger.info(f"Training model: {model_type}")

    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=config["train"]["rf_n_estimators"],
            max_depth=config["train"]["rf_max_depth"],
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "logistic_regression":
        model = LogisticRegression(
            max_iter=config["train"]["lr_max_iter"],
            C=config["train"]["lr_C"],
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model_type: '{model_type}'. Choose 'random_forest' or 'logistic_regression'.")

    model.fit(X_train, y_train)
    logger.info("Training complete.")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)
