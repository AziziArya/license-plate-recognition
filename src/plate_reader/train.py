"""Train a character classifier on a folder-per-class dataset and report held-out accuracy.

    python -m plate_reader.train --data path/to/digits --model logreg --out models/logreg
    python -m plate_reader.train --data path/to/digits --model mlp    --out models/mlp
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .dataset import load_folder_dataset
from .models import make_classifier


def evaluate(clf, X, y) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    pred = np.array([clf.labels[i] for i in clf.predict_proba(X).argmax(axis=1)])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "n": int(len(y)),
        "errors": int((pred != y).sum()),
        "labels": clf.labels,
        "confusion_matrix": confusion_matrix(y, pred, labels=clf.labels).tolist(),
    }


def train(data: str, kind: str, out: str, test_size: float = 0.2, seed: int = 42,
          epochs: int = 40, verbose: bool = True) -> dict:
    from sklearn.model_selection import train_test_split

    X, y, labels = load_folder_dataset(data)
    counts = {lab: int((y == lab).sum()) for lab in labels}
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    kwargs = {"seed": seed}
    if kind == "mlp":
        kwargs["epochs"] = epochs
    clf = make_classifier(kind, **kwargs)
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    report = {
        "model": kind, "data": os.path.abspath(data), "class_counts": counts,
        "train_size": int(len(y_tr)), "test_size": int(len(y_te)), "split_seed": seed,
        "train_seconds": round(time.time() - t0, 1),
        "test": evaluate(clf, X_te, y_te),
    }
    clf.save(out)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    if verbose:
        t = report["test"]
        print(f"{kind}: {len(y)} images, {len(labels)} classes {labels}")
        print(f"held-out test ({t['n']} images, stratified {int(test_size * 100)}%): "
              f"accuracy {t['accuracy']:.4f}  macro-F1 {t['macro_f1']:.4f}  errors {t['errors']}")
        print(f"saved to {out}")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train a plate character classifier")
    p.add_argument("--data", required=True, help="folder with one sub-folder per class (e.g. 1 … 9)")
    p.add_argument("--model", choices=["logreg", "mlp"], default="logreg")
    p.add_argument("--out", default=None, help="output folder (default models/<model>)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40, help="MLP only")
    a = p.parse_args(argv)
    train(a.data, a.model, a.out or os.path.join("models", a.model), a.test_size, a.seed, a.epochs)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
