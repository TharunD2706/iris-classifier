"""Train and compare ML classifiers on the Iris dataset, save the best model.

Run:  python train.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
MODELS.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)

RANDOM_STATE = 42
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    class_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    results = {}
    print(f"{'Model':<22}{'CV acc (5-fold)':<18}{'Test acc':<10}")
    print("-" * 50)
    for name, model in candidates.items():
        cv = cross_val_score(model, X_train, y_train, cv=5).mean()
        model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = {"cv_accuracy": round(cv, 4), "test_accuracy": round(test_acc, 4)}
        print(f"{name:<22}{cv:<18.4f}{test_acc:<10.4f}")

    # Pick the best by cross-validation accuracy (not the test set, to avoid leakage)
    best_name = max(results, key=lambda n: results[n]["cv_accuracy"])
    best_model = candidates[best_name]
    print(f"\nBest model (by CV): {best_name}")

    y_pred = best_model.predict(X_test)
    print("\nClassification report (test set):")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Save artifacts
    joblib.dump({"model": best_model, "class_names": class_names,
                 "feature_names": list(X.columns)}, MODELS / "iris_model.joblib")
    (MODELS / "metrics.json").write_text(json.dumps(
        {"best_model": best_name, "results": results}, indent=2))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=class_names, cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix - {best_name}")
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Model comparison plot
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = list(results)
    ax.barh(names, [results[n]["cv_accuracy"] for n in names], color="#4f8bf9")
    ax.set_xlim(0.8, 1.0)
    ax.set_xlabel("5-fold CV accuracy")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(ASSETS / "model_comparison.png", dpi=150)
    plt.close(fig)

    print("\nSaved: models/iris_model.joblib, models/metrics.json, assets/*.png")


if __name__ == "__main__":
    main()
