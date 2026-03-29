"""
Stage 1: Data Loading
Loads the Titanic dataset (built into seaborn/sklearn or generated synthetically).
Dataset: Titanic survival prediction - predict whether a passenger survived (1) or not (0).
"""

import argparse
import logging
import os
import yaml
import numpy as np
import pandas as pd


def get_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(name)


def _get_titanic_data() -> pd.DataFrame:
    """Load Titanic data from sklearn or generate a realistic version."""
    # Try sklearn's built-in fetch
    try:
        from sklearn.datasets import fetch_openml
        titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
        df = titanic.frame
        # Standardize column names
        df.columns = [c.lower() for c in df.columns]
        df = df.rename(columns={"survived": "Survived", "pclass": "Pclass",
                                  "sex": "Sex", "age": "Age", "sibsp": "SibSp",
                                  "parch": "Parch", "fare": "Fare", "embarked": "Embarked"})
        df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
        df["Survived"] = df["Survived"].astype(int)
        return df
    except Exception:
        pass

    # Fallback: generate synthetic Titanic-like data
    return _generate_synthetic_titanic()


def _generate_synthetic_titanic(n: int = 891, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic Titanic dataset with realistic distributions."""
    rng = np.random.default_rng(random_state)

    pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], size=n, p=[0.65, 0.35])
    age = np.where(rng.random(n) < 0.2, np.nan,
                   np.clip(rng.normal(30, 14, n), 1, 80))
    sibsp = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.68, 0.23, 0.05, 0.02, 0.02])
    parch = rng.choice([0, 1, 2, 3], size=n, p=[0.76, 0.13, 0.09, 0.02])
    fare = np.where(pclass == 1, rng.uniform(30, 512, n),
           np.where(pclass == 2, rng.uniform(10, 75, n),
                    rng.uniform(5, 35, n)))
    embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])

    # Survival logic: women and 1st class more likely to survive
    survival_prob = (
        0.2
        + 0.45 * (sex == "female")
        + 0.2 * (pclass == 1)
        + 0.05 * (pclass == 2)
        - 0.05 * (age > 60)
        + rng.uniform(-0.1, 0.1, n)
    )
    survived = (rng.random(n) < np.clip(survival_prob, 0.05, 0.95)).astype(int)

    return pd.DataFrame({
        "Survived": survived, "Pclass": pclass, "Sex": sex,
        "Age": age, "SibSp": sibsp, "Parch": parch,
        "Fare": fare, "Embarked": embarked,
    })


def data_load(config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = get_logger("DATA_LOAD", config["base"]["log_level"])
    raw_path = config["data_load"]["raw_data_path"]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)

    logger.info("Loading Titanic dataset...")
    df = _get_titanic_data()
    df.to_csv(raw_path, index=False)

    logger.info(f"Dataset saved to {raw_path} — shape: {df.shape}")
    logger.info(f"Survival rate: {df['Survived'].mean():.2%}")
    logger.info(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    data_load(args.config)
