"""Basic sanity tests. Run:  pytest   (after python train.py)"""
from predict import predict


def test_setosa():
    species, _ = predict(5.1, 3.5, 1.4, 0.2)
    assert species == "setosa"


def test_versicolor():
    species, _ = predict(6.0, 2.9, 4.5, 1.5)
    assert species == "versicolor"


def test_virginica():
    species, _ = predict(6.7, 3.0, 5.8, 2.2)
    assert species == "virginica"
