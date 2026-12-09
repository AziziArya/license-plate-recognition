"""Synthetic characters and plates drawn with OpenCV's built-in Hershey font.

Used by the tests and by `python -m plate_reader.demo`, so the whole pipeline can run
without any third-party dataset or image. The digits are Latin (1–9), not Persian —
they only exercise the pipeline; they are not a substitute for real plate data.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_char(label: str, rng: np.random.Generator, size=(40, 80)) -> np.ndarray:
    w, h = size
    img = np.full((h, w), 255, np.uint8)
    scale = rng.uniform(2.0, 2.5)
    thick = int(rng.integers(5, 8))
    (tw, th), _ = cv2.getTextSize(label, FONT, scale, thick)
    x = (w - tw) // 2 + int(rng.integers(-2, 3))
    y = (h + th) // 2 + int(rng.integers(-3, 4))
    cv2.putText(img, label, (x, y), FONT, scale, 0, thick, cv2.LINE_AA)
    angle = rng.uniform(-6, 6)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    noise = rng.normal(0, 12, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_dataset(root: str, labels="123456789", per_class: int = 60, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    for lab in labels:
        os.makedirs(os.path.join(root, lab), exist_ok=True)
        for i in range(per_class):
            cv2.imwrite(os.path.join(root, lab, f"{lab}_{i:04d}.png"), draw_char(lab, rng))
    return root


def draw_plate(text: str, seed: int = 0) -> np.ndarray:
    """White 410 x 90 plate with black characters (up to ~8 characters fit)."""
    rng = np.random.default_rng(seed)
    w, h = 410, 90
    img = np.full((h, w), 255, np.uint8)
    cv2.rectangle(img, (1, 1), (w - 2, h - 2), 0, 2)
    x = 20
    for ch in text:
        if ch == " ":
            x += 30
            continue
        (tw, th), _ = cv2.getTextSize(ch, FONT, 1.9, 6)
        cv2.putText(img, ch, (x, (h + th) // 2), FONT, 1.9, 0, 6, cv2.LINE_AA)
        x += tw + 10
    img = np.clip(img.astype(np.float32) + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    # remove the border so it is not read as a character column
    img[:3, :] = img[-3:, :] = 255
    img[:, :3] = img[:, -3:] = 255
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
