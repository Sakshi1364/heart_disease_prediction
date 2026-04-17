"""
main.py
-------
🔥 Central entry point — runs the complete Heart Disease Prediction pipeline.

Usage:
    python main.py                  # Full pipeline (no tuning)
    python main.py --tune           # RF with GridSearchCV hyperparameter tuning
    python main.py --no-eda         # Skip EDA plots (faster)
"""
print("🚀 MAIN FILE STARTED")
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocessing import load_data, eda, preprocess
from src.random_forest_model import run_random_forest


def parse_args():
    parser = argparse.ArgumentParser(
        description="Heart Disease Prediction — ML Pipeline"
    )
    parser.add_argument("--tune",   action="store_true",
                        help="Enable GridSearchCV tuning for Random Forest")
    parser.add_argument("--no-eda", action="store_true",
                        help="Skip EDA plots (faster)")
    return parser.parse_args()


def banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║   🩺  Heart Disease Prediction — ML Project              ║
║   BTech CSE-AIML | Random Forest Classifier             ║
╚══════════════════════════════════════════════════════════╝
    """)


def main():
    banner()
    args = parse_args()

    print("📂 Step 1: Loading Dataset...")
    df = load_data()

    if not args.no_eda:
        print("\n📊 Step 2: Exploratory Data Analysis...")
        eda(df, save_plots=True)
    else:
        print("\n⏭  Skipping EDA (--no-eda flag set)")

    print("\n⚙️  Step 3: Preprocessing Data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    print("\n🌲 Step 4: Training Random Forest...")
    _, rf_metrics = run_random_forest(
        X_train, X_test, y_train, y_test,
        feature_names, tune=args.tune
    )

    print("\n" + "="*55)
    print("   ✅  PIPELINE COMPLETE")
    print("="*55)
    print(f"\n  Random Forest:")
    print(f"    Accuracy  : {rf_metrics['accuracy']:.4f}")
    print(f"    F1-Score  : {rf_metrics['f1']:.4f}")
    if rf_metrics.get('roc_auc'):
        print(f"    ROC-AUC   : {rf_metrics['roc_auc']:.4f}")
    print("\n  📁 Results saved in:  results/")
    print("  💾 Model saved in:    models/")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()