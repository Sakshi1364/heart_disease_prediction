"""
src/data_preprocessing.py
--------------------------
Handles data loading, EDA, cleaning, scaling, and train/test split.

Run standalone:
    python src/data_preprocessing.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "heart.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]


def load_data(path=DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "👉 Run:  python data/download_data.py\n"
            "   OR download from Kaggle and save as data/heart.csv"
        )
    df = pd.read_csv(path, na_values="?")
    if df.shape[1] == 14 and df.columns[0] not in COLUMNS:
        df.columns = COLUMNS
    if df["target"].nunique() > 2:
        df["target"] = (df["target"] > 0).astype(int)
    print(f"✅ Data loaded  |  Shape: {df.shape}")
    return df


def eda(df: pd.DataFrame, save_plots=True):
    print("\n" + "="*55)
    print("   📊  EXPLORATORY DATA ANALYSIS")
    print("="*55)
    print("\n[1] First 5 rows:"); print(df.head())
    print("\n[2] Dataset Info:"); print(df.info())
    print("\n[3] Statistical Summary:"); print(df.describe().round(2))
    print("\n[4] Missing Values:"); print(df.isnull().sum())
    print(f"\n[5] Target Distribution:\n{df['target'].value_counts()}")

    # Plot 1: Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df["target"].value_counts().plot.pie(
        ax=axes[0], autopct="%1.1f%%", labels=["No Disease", "Disease"],
        colors=["#2E86AB", "#E84855"], startangle=90)
    axes[0].set_title("Target Distribution", fontweight="bold")
    axes[0].set_ylabel("")
    sns.countplot(data=df, x="target", hue="sex", palette="Set2", ax=axes[1])
    axes[1].set_title("Disease by Sex", fontweight="bold")
    axes[1].set_xticklabels(["No Disease", "Disease"])
    axes[1].legend(title="Sex", labels=["Female", "Male"])
    plt.tight_layout()
    _save_or_show(fig, "eda_target_distribution.png", save_plots)

    # Plot 2: Age distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="age", hue="target", bins=20, kde=True,
                 palette=["#2E86AB", "#E84855"], ax=ax)
    ax.set_title("Age Distribution by Target", fontweight="bold")
    ax.legend(title="Target", labels=["No Disease", "Disease"])
    plt.tight_layout()
    _save_or_show(fig, "eda_age_distribution.png", save_plots)

    # Plot 3: Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, "eda_correlation_heatmap.png", save_plots)

    # Plot 4: Box plots
    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(14, 4))
    for ax, col in zip(axes, numeric_cols):
        sns.boxplot(data=df, x="target", y=col, palette=["#2E86AB", "#E84855"], ax=ax)
        ax.set_title(col, fontweight="bold")
        ax.set_xticklabels(["No Disease", "Disease"])
    fig.suptitle("Key Features vs Target (Box Plots)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_or_show(fig, "eda_boxplots.png", save_plots)


def _save_or_show(fig, filename, save):
    if save:
        path = os.path.join(RESULTS_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  💾 Saved → {path}")
    plt.show()
    plt.close(fig)


def preprocess(df: pd.DataFrame, test_size=0.2, random_state=42, scale=True):
    df = df.dropna().copy()
    print(f"✅ After dropping NaN rows  |  Shape: {df.shape}")
    X = df.drop("target", axis=1)
    y = df["target"]
    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)
        print("✅ Features scaled with StandardScaler")
    print(f"   Train size : {X_train.shape[0]} samples")
    print(f"   Test  size : {X_test.shape[0]} samples")
    return X_train, X_test, y_train.values, y_test.values, scaler, feature_names


if __name__ == "__main__":
    df = load_data()
    eda(df)
    X_train, X_test, y_train, y_test, scaler, features = preprocess(df)
    print("\n✅ Preprocessing complete.")