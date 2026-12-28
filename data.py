"""Member 1: load, clean, split."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{}.data"
SITES = ["cleveland", "hungarian", "switzerland", "va"]
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
SEED = 42

def load_data():
    cache = Path("data/heart.csv")
    if cache.exists():
        return pd.read_csv(cache)
    df = pd.concat([pd.read_csv(URL.format(s), names=COLS, na_values="?") for s in SITES],
                   ignore_index=True)
    df[["chol", "trestbps"]] = df[["chol", "trestbps"]].replace(0, np.nan)  # 0 = not recorded
    df["target"] = (df["target"] > 0).astype(int)  # 1 = heart disease
    df = df.drop_duplicates().reset_index(drop=True)
    cache.parent.mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
    return df

def make_split():
    df = load_data()
    train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=SEED)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

def load_split(name):
    df = pd.read_csv(f"data/{name}.csv")
    return df.drop(columns="target"), df["target"]

if __name__ == "__main__":
    make_split()
