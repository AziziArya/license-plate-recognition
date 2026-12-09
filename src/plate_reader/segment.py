"""Character segmentation by vertical (column) projection — the original project's method.

1. resize the plate crop to 410 x 90, grayscale, blur
2. threshold (fixed 64 like the original, or Otsu)
3. count ink pixels in every column (the "projection" curve)
   (long horizontal frame lines are erased first)
4. runs of columns above `line_threshold` whose width is between `min_width` and
   `max_width` are characters; much wider runs are skipped and mark a gap
5. each character is trimmed vertically with the row projection
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

PLATE_W, PLATE_H = 410, 90


@dataclass
class SegmentConfig:
    threshold: str | int = "otsu"   # "otsu" or a fixed value such as 64 (original)
    blur: int = 3
    line_threshold: int = 5         # min ink pixels in a column to count as "ink"
    min_width: int = 15
    max_width: int = 50
    min_height_ratio: float = 0.35  # drop runs whose ink is shorter than this x plate height
    remove_lines: bool = True       # erase plate-frame lines (rows that are mostly ink)
    line_row_ratio: float = 0.5


@dataclass
class CharBox:
    x0: int
    x1: int
    y0: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def preprocess(plate_bgr: np.ndarray, cfg: SegmentConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (resized BGR plate, binary ink mask with ink = 255)."""
    plate = cv2.resize(plate_bgr, (PLATE_W, PLATE_H))
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    if cfg.blur:
        gray = cv2.blur(gray, (cfg.blur, cfg.blur))
    if cfg.threshold == "otsu":
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, ink = cv2.threshold(gray, int(cfg.threshold), 255, cv2.THRESH_BINARY_INV)
    if cfg.remove_lines:
        ink = remove_frame_lines(ink, cfg.line_row_ratio)
    return plate, ink


def remove_frame_lines(ink: np.ndarray, row_ratio: float = 0.5) -> np.ndarray:
    """A plate's border shows up as rows that are ink across most of the width; those rows
    would add ink to every column and merge all characters into one run, so clear them."""
    ink = ink.copy()
    full_rows = (ink > 0).mean(axis=1) > row_ratio
    ink[full_rows, :] = 0
    return ink


def column_projection(ink: np.ndarray) -> np.ndarray:
    return (ink > 0).sum(axis=0)


def find_runs(profile: np.ndarray, level: int) -> List[Tuple[int, int]]:
    """[start, end) index pairs where profile >= level."""
    on = profile >= level
    runs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(on)))
    return runs


def segment(plate_bgr: np.ndarray, cfg: SegmentConfig | None = None):
    """Returns (resized plate, ink mask, list of CharBox, list of gap positions)."""
    cfg = cfg or SegmentConfig()
    plate, ink = preprocess(plate_bgr, cfg)
    boxes, gaps = [], []
    for x0, x1 in find_runs(column_projection(ink), cfg.line_threshold):
        w = x1 - x0
        if w > cfg.max_width:
            gaps.append(len(boxes))
            continue
        if w <= cfg.min_width:
            continue
        rows = np.nonzero((ink[:, x0:x1] > 0).sum(axis=1))[0]
        if len(rows) == 0:
            continue
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        if (y1 - y0) < cfg.min_height_ratio * PLATE_H:
            continue  # small marks (screws, dots, the word «ایران»)
        boxes.append(CharBox(x0, x1, y0, y1))
    return plate, ink, boxes, gaps
