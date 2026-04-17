"""
src/random_forest_model.py
--------------------------
Random Forest Classifier for Heart Disease Prediction.

Run standalone:
    python src/random_forest_model.py
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.data_preprocessing import load_data, preprocess
from src.utils import evaluate_model, plot_confusion_matrix, plot_roc_curve

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL_PATH  = os.path.join(MODELS_DIR, "rf_model.pkl")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_rf(X_train, y_train, tune_hyperparams=True) -> RandomForestClassifier:
    if tune_hyperparams:
        print("\n🔍 Tuning hyperparameters with GridSearchCV (5-fold CV) ...")
        param_grid = {
            "n_estimators"     : [100, 200, 300],
            "max_depth"        : [None, 5, 10, 15],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf" : [1, 2, 4],
            "max_features"     : ["sqrt", "log2"],
        }
        rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(rf_base, param_grid, cv=5,
                                   scoring="accuracy", n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        print(f"\n✅ Best Parameters: {grid_search.best_params_}")
        print(f"   Best CV Accuracy: {grid_search.best_score_:.4f}")
        return grid_search.best_estimator_
    else:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        return model


def cross_validate_rf(model, X_train, y_train):
    print("\n📊 10-Fold Cross-Validation Results:")
    scores = cross_val_score(model, X_train, y_train, cv=10, scoring="accuracy")
    print(f"   Fold Scores  : {[round(s, 3) for s in scores]}")
    print(f"   Mean Accuracy: {scores.mean():.4f}  ±  {scores.std():.4f}")
    return scores


def plot_feature_importance(model, feature_names, save=True):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features    = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = sns.color_palette("Blues_r", len(sorted_features))
    bars = ax.barh(sorted_features[::-1], sorted_importances[::-1], color=colors[::-1])
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xlabel("Importance Score (Gini Impurity)")
    ax.set_title("🌲 Random Forest — Feature Importance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "rf_feature_importance.png")
        plt.savefig(path, dpi=150)
        print(f"  💾 Saved → {path}")
    plt.show()


def save_model(model, path=MODEL_PATH):
    joblib.dump(model, path)
    print(f"  💾 Model saved → {path}")


def load_model(path=MODEL_PATH) -> RandomForestClassifier:
    return joblib.load(path)


def run_random_forest(X_train, X_test, y_train, y_test,
                      feature_names, tune=False):
    print("\n" + "="*55)
    print("   🌲  RANDOM FOREST CLASSIFIER")
    print("="*55)

    model   = build_rf(X_train, y_train, tune_hyperparams=tune)
    cross_validate_rf(model, X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = evaluate_model(y_test, y_pred, y_proba, model_name="Random Forest")
    plot_confusion_matrix(y_test, y_pred, model_name="Random Forest")
    plot_roc_curve(y_test, y_proba, model_name="Random Forest")
    plot_feature_importance(model, feature_names)
    save_model(model)

    return model, metrics


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)
    run_random_forest(X_train, X_test, y_train, y_test, feature_names, tune=False)