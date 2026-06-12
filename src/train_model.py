"""
train_model.py
Trains multiple classifiers on the phishing email dataset and saves the best model.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_extraction import EmailFeaturePipeline

# ─────────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "phishing_emails.csv")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "phishing_model.pkl")


# ─────────────────────────────────────────────
def load_data():
    print("[*] Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Rows: {len(df)} | Phishing: {df['label'].sum()} | Safe: {(df['label']==0).sum()}")
    return df


def train_and_evaluate(X_train, X_test, y_train, y_test, pipeline: EmailFeaturePipeline):
    print("\n[*] Transforming features...")
    X_train_feat = pipeline.fit_transform(X_train)
    X_test_feat = pipeline.transform(X_test)

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_split=5,
            random_state=42, n_jobs=-1, class_weight="balanced"
        ),
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.1),
    }

    results = {}
    best_f1 = 0
    best_model = None
    best_name = ""

    print("\n" + "=" * 65)
    print(f"  {'Model':<30} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
    print("=" * 65)

    for name, clf in classifiers.items():
        clf.fit(X_train_feat, y_train)
        y_pred = clf.predict(X_test_feat)
        y_prob = clf.predict_proba(X_test_feat)[:, 1] if hasattr(clf, "predict_proba") else y_pred

        acc   = accuracy_score(y_test, y_pred)
        prec  = precision_score(y_test, y_pred, zero_division=0)
        rec   = recall_score(y_test, y_pred, zero_division=0)
        f1    = f1_score(y_test, y_pred, zero_division=0)
        auc   = roc_auc_score(y_test, y_prob)

        results[name] = dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc,
                             model=clf, y_pred=y_pred, y_prob=y_prob)

        print(f"  {name:<30} {acc:>6.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {auc:>6.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = clf
            best_name = name

    print("=" * 65)
    print(f"\n[OK] Best model: {best_name} (F1={best_f1:.4f})")

    print(f"\n[*] Detailed report for {best_name}:")
    print(classification_report(y_test, results[best_name]["y_pred"],
                                 target_names=["Safe", "Phishing"]))

    return results, best_model, best_name, X_test_feat


def save_model(model, pipeline: EmailFeaturePipeline):
    os.makedirs(MODELS_DIR, exist_ok=True)
    bundle = {"model": model, "pipeline": pipeline}
    joblib.dump(bundle, BEST_MODEL_PATH)
    size_kb = os.path.getsize(BEST_MODEL_PATH) / 1024
    print(f"[OK] Model saved -> {BEST_MODEL_PATH} ({size_kb:.1f} KB)")


def main():
    # 1. Load data
    df = load_data()

    # 2. Split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,
                                          stratify=df["label"])
    y_train = train_df["label"].values
    y_test  = test_df["label"].values

    # 3. Feature pipeline
    pipeline = EmailFeaturePipeline(max_tfidf_features=300)

    # 4. Train all models, pick best
    results, best_model, best_name, X_test_feat = train_and_evaluate(
        train_df, test_df, y_train, y_test, pipeline
    )

    # 5. Save best model + pipeline
    save_model(best_model, pipeline)

    # 6. Persist results for evaluate_model.py
    results_simple = {k: {m: v for m, v in r.items() if m not in ("model", "y_pred", "y_prob")}
                       for k, r in results.items()}
    import json
    results_path = os.path.join(MODELS_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "best_model": best_name,
            "results": results_simple,
            "y_test": y_test.tolist(),
            "y_pred": results[best_name]["y_pred"].tolist(),
            "y_prob": results[best_name]["y_prob"].tolist(),
        }, f, indent=2)
    print(f"[OK] Results saved -> {results_path}")
    print("\n[OK] Training complete! Run evaluate_model.py to see confusion matrix & plots.\n")


if __name__ == "__main__":
    main()
