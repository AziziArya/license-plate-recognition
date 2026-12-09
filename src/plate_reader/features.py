"""Turn a single character image into a fixed-length feature vector.

The SAME function is used for training images and for characters cut out of a plate,
so the classifier always sees inputs prepared the same way. (In the original notebook,
training used raw grayscale crops while inference used thresholded + blurred crops.)
"""
from __future__ import annotations

import cv2
import numpy as np

CHAR_W, CHAR_H = 8, 32          # same 8 x 32 = 256 features as the original project
N_FEATURES = CHAR_W * CHAR_H


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold -> ink = 255, background = 0 (works for dark-on-light glyphs)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def crop_to_ink(bw: np.ndarray, pad: int = 1) -> np.ndarray:
    ys, xs = np.nonzero(bw)
    if len(xs) == 0:
        return bw
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, bw.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, bw.shape[1])
    return bw[y0:y1, x0:x1]


def char_features(img: np.ndarray) -> np.ndarray:
    """BGR / gray character image -> float32 vector of length 256 in [0, 1]."""
    bw = crop_to_ink(binarize(to_gray(img)))
    small = cv2.resize(bw, (CHAR_W, CHAR_H), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).reshape(-1)
