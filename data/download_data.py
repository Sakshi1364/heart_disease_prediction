"""
data/download_data.py
---------------------
Downloads the UCI Heart Disease (Cleveland) dataset.
Run this once before starting the project.
"""

import urllib.request
import os
import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

SAVE_PATH = os.path.join(os.path.dirname(__file__), "heart.csv")


def download():
    print("📥 Downloading Heart Disease Dataset...")
    try:
        urllib.request.urlretrieve(URL, "raw.data")
        df = pd.read_csv("raw.data", header=None, names=COLUMNS, na_values="?")
        df["target"] = (df["target"] > 0).astype(int)
        df.to_csv(SAVE_PATH, index=False)
        os.remove("raw.data")
        print(f"✅ Dataset saved to: {SAVE_PATH}")
        print(f"   Shape: {df.shape}  |  Target distribution:\n{df['target'].value_counts()}")
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("   👉 Manually download from: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset")
        print("      Save the CSV as  data/heart.csv")


if __name__ == "__main__":
    download()