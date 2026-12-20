"""Command-line prediction.

Example:
    python predict.py 5.1 3.5 1.4 0.2
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "iris_model.joblib"


def predict(sepal_length, sepal_width, petal_length, petal_width):
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                       columns=bundle["feature_names"])
    model = bundle["model"]
    idx = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    return bundle["class_names"][idx], dict(zip(bundle["class_names"], probs))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: python predict.py <sepal_length> <sepal_width> <petal_length> <petal_width>")
    values = [float(v) for v in sys.argv[1:]]
    species, probs = predict(*values)
    print(f"Predicted species: {species}")
    for name, p in probs.items():
        print(f"  {name:<12}{p:.1%}")
