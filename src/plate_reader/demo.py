"""End-to-end demo without any dataset: synthetic training digits -> train -> read synthetic plates.

    python -m plate_reader.demo --out demo_output
"""
from __future__ import annotations

import argparse
import os

import cv2

from .models import make_classifier
from .dataset import load_folder_dataset
from .recognize import annotate, read_plate
from .synthetic import draw_plate, make_dataset


def run(out: str = "demo_output", seed: int = 0) -> list:
    data = make_dataset(os.path.join(out, "synthetic_digits"), per_class=60, seed=seed)
    X, y, _ = load_folder_dataset(data)
    clf = make_classifier("logreg").fit(X, y)
    results = []
    for i, text in enumerate(["1234567", "9876543", "5182936"]):
        res = read_plate(draw_plate(text, seed=seed + i), clf)
        cv2.imwrite(os.path.join(out, f"plate_{i + 1}.png"), annotate(res))
        print(f"expected {text!r:14} read {res.text!r}")
        results.append((text, res.text))
    return results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Synthetic end-to-end demo")
    p.add_argument("--out", default="demo_output")
    a = p.parse_args(argv)
    run(a.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
