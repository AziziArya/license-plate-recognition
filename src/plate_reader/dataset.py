"""Folder-per-class character dataset:

    data/
      1/  *.jpg
      2/  *.jpg
      ...
      9/  *.jpg

The folder name is the label. Any set of folder names works (e.g. add `0/` or letter folders).
"""
from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np

from .features import N_FEATURES, char_features

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def read_image(path: str) -> np.ndarray | None:
    """cv2.imread that also works with non-ASCII (e.g. Persian) Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_folder_dataset(root: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    labels = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("."))
    if not labels:
        raise FileNotFoundError(f"No class folders found in {root!r}")
    X, y, skipped = [], [], 0
    for label in labels:
        folder = os.path.join(root, label)
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(IMAGE_EXT):
                continue
            img = read_image(os.path.join(folder, name))
            if img is None:
                skipped += 1
                continue
            X.append(char_features(img))
            y.append(label)
    if not X:
        raise FileNotFoundError(f"No images found under {root!r}")
    if skipped:
        print(f"warning: {skipped} unreadable file(s) skipped")
    return np.asarray(X, np.float32).reshape(-1, N_FEATURES), np.asarray(y), labels
