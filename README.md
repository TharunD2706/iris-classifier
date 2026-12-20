# 🌸 AI-Based Iris Flower Classification System

A small, end-to-end machine learning project: it trains and compares several classification algorithms on the classic Iris dataset, picks the best one using cross-validation, and serves predictions through an interactive Streamlit web app and a command-line tool.

**Author:** Tharun D

## Features

- Compares 4 classifiers: Logistic Regression, K-Nearest Neighbors, SVM (RBF), Random Forest
- Model selection by 5-fold cross-validation (the test set is used only for final evaluation)
- Feature scaling via scikit-learn `Pipeline`
- Evaluation: accuracy, precision/recall/F1, confusion matrix
- Interactive web app with sliders, live prediction and class probabilities
- CLI prediction script and basic automated tests
- No dataset download needed: Iris ships with scikit-learn

## Tech stack

Python, scikit-learn, pandas, NumPy, Matplotlib, Streamlit, joblib, pytest

## Project structure

```
iris-classifier/
├── app.py              # Streamlit web app
├── train.py            # trains, compares and saves the best model
├── predict.py          # CLI prediction
├── test_model.py       # pytest sanity tests
├── models/             # saved model + metrics.json
├── assets/             # generated charts
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/<your-username>/iris-classifier.git
cd iris-classifier
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train.py                 # train + evaluate (regenerates models/ and assets/)
streamlit run app.py            # launch the web app
python predict.py 5.1 3.5 1.4 0.2   # CLI example -> setosa
pytest                          # run tests
```

## Results

| Model | 5-fold CV accuracy | Test accuracy |
|---|---|---|
| Logistic Regression | 0.958 | 0.933 |
| K-Nearest Neighbors | 0.967 | 0.933 |
| SVM (RBF) | 0.967 | 0.967 |
| Random Forest | 0.950 | 0.900 |

Best model by cross-validation: **K-Nearest Neighbors**. Results may vary slightly across scikit-learn versions. Run `python train.py` to reproduce them.

![Model comparison](assets/model_comparison.png)
![Confusion matrix](assets/confusion_matrix.png)

## How it works

1. **Data:** 150 samples, 4 features (sepal/petal length and width), 3 species (setosa, versicolor, virginica).
2. **Split:** 80/20 stratified train/test split.
3. **Train & compare:** each model is cross-validated on the training set.
4. **Select & evaluate:** the best model is chosen by CV score, then evaluated once on the held-out test set.
5. **Serve:** the saved pipeline is loaded by the Streamlit app and CLI.

## Possible improvements

- Hyperparameter tuning with `GridSearchCV`
- Deploy on Streamlit Community Cloud
- Swap in a larger dataset or add image-based flower classification

## License

MIT
