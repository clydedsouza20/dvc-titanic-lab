"""
Stage 2: Preprocessing — Titanic-specific feature engineering.

Steps:
  - Impute missing Age (median) and Embarked (mode)
  - Encode Sex and Embarked as integers
  - Engineer FamilySize = SibSp + Parch + 1
  - Engineer IsAlone flag
  - Drop low-value columns
  - Scale numeric features
  - Stratified train/test split
"""

import argparse
import logging
import os
import yaml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def get_logger(name, log_level="INFO"):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(name)


def preprocess(config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = get_logger("PREPROCESS", config["base"]["log_level"])

    raw_path = config["data_load"]["raw_data_path"]
    train_path = config["preprocess"]["train_path"]
    test_path = config["preprocess"]["test_path"]
    test_size = config["preprocess"]["test_size"]
    target = config["preprocess"]["target_column"]
    random_state = config["base"]["random_state"]

    os.makedirs(os.path.dirname(train_path), exist_ok=True)

    logger.info(f"Loading raw data from {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Raw shape: {df.shape}  |  Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # --- Imputation ---
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # --- Feature engineering ---
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # --- Encoding ---
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    # Keep only model-relevant features
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
                "Embarked", "FamilySize", "IsAlone"]
    df = df[features + [target]].dropna()

    logger.info(f"Processed shape: {df.shape}")
    logger.info(f"Survival rate: {df[target].mean():.2%}")

    # --- Split ---
    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # --- Scale ---
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=features)

    train_df = X_train_scaled.copy()
    train_df[target] = y_train.values
    test_df = X_test_scaled.copy()
    test_df[target] = y_test.values

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info(f"Train set → {train_path}  shape: {train_df.shape}")
    logger.info(f"Test set  → {test_path}   shape: {test_df.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    preprocess(args.config)
