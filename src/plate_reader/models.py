"""Character classifiers with one interface: fit / predict_proba / save / load.

- "logreg": scikit-learn Logistic Regression (the project's first model)
- "mlp":    Keras MLP  256 -> 256 -> BatchNorm -> 128 -> Dropout(0.3) -> 64 -> Dropout(0.2) -> softmax
            (the project's second model, trained for 40 epochs)
"""
from __future__ import annotations

import json
import os
from typing import List

import numpy as np

META = "classifier.json"


class LogRegClassifier:
    kind = "logreg"

    def __init__(self, C: float = 1.0, max_iter: int = 5000, seed: int = 0) -> None:
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
        self.labels: List[str] = []

    def fit(self, X, y, **_):
        self.labels = sorted(set(y.tolist()))
        idx = np.array([self.labels.index(v) for v in y])
        self.model.fit(X, idx)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X, np.float32))

    def save(self, directory: str) -> None:
        import joblib

        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.model, os.path.join(directory, "logreg.joblib"))
        _write_meta(directory, self.kind, self.labels)

    @classmethod
    def _load(cls, directory: str, labels):
        import joblib

        obj = cls.__new__(cls)
        obj.model = joblib.load(os.path.join(directory, "logreg.joblib"))
        obj.labels = labels
        return obj


class MLPClassifier:
    kind = "mlp"

    def __init__(self, epochs: int = 40, learning_rate: float = 1e-3, batch_size: int = 32, seed: int = 0) -> None:
        self.epochs, self.learning_rate, self.batch_size, self.seed = epochs, learning_rate, batch_size, seed
        self.model = None
        self.labels: List[str] = []

    def _build(self, n_in: int, n_out: int):
        import keras
        from keras import layers

        keras.utils.set_random_seed(self.seed)
        model = keras.Sequential([
            keras.Input(shape=(n_in,)),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(n_out, activation="softmax"),
        ])
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, X, y, X_val=None, y_val=None, verbose: int = 0):
        self.labels = sorted(set(y.tolist()))
        idx = np.array([self.labels.index(v) for v in y])
        self.model = self._build(X.shape[1], len(self.labels))
        val = None
        if X_val is not None:
            val = (X_val, np.array([self.labels.index(v) for v in y_val]))
        self.history = self.model.fit(X, idx, epochs=self.epochs, batch_size=self.batch_size,
                                      validation_data=val, verbose=verbose)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict(np.asarray(X, np.float32), verbose=0)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.model.save(os.path.join(directory, "mlp.keras"))
        _write_meta(directory, self.kind, self.labels)

    @classmethod
    def _load(cls, directory: str, labels):
        import keras

        obj = cls.__new__(cls)
        obj.model = keras.models.load_model(os.path.join(directory, "mlp.keras"))
        obj.labels = labels
        return obj


KINDS = {"logreg": LogRegClassifier, "mlp": MLPClassifier}


def make_classifier(kind: str, **kwargs):
    if kind not in KINDS:
        raise ValueError(f"Unknown model kind {kind!r}; choose from {sorted(KINDS)}")
    return KINDS[kind](**kwargs)


def _write_meta(directory: str, kind: str, labels: List[str]) -> None:
    with open(os.path.join(directory, META), "w", encoding="utf-8") as fh:
        json.dump({"kind": kind, "labels": labels}, fh, ensure_ascii=False, indent=2)


def load_classifier(directory: str):
    with open(os.path.join(directory, META), encoding="utf-8") as fh:
        meta = json.load(fh)
    return KINDS[meta["kind"]]._load(directory, meta["labels"])
