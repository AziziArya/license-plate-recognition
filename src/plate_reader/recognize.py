"""Plate crop -> characters -> text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from .features import char_features
from .segment import CharBox, SegmentConfig, segment

UNKNOWN = "?"


@dataclass
class CharResult:
    box: CharBox
    label: str
    confidence: float


LETTER = "?"


@dataclass
class PlateResult:
    text: str
    chars: List[CharResult] = field(default_factory=list)
    plate: np.ndarray | None = None   # resized plate (BGR)
    ink: np.ndarray | None = None     # binary mask used for segmentation
    formatted: str | None = None      # Iranian layout, e.g. "12 ? 365 - 11" (None if it does not fit)


def format_iran_plate(chars: List[CharResult], gaps: List[int]) -> str | None:
    """Standard Iranian plate: 2 digits, 1 letter, 3 digits, 2-digit region code (8 symbols).

    The classifier only knows digits, so the letter is shown as '?':
    - 8 boxes found  -> the 3rd box is the letter (whatever digit the model guessed is ignored)
    - 7 boxes with a gap before box 3 -> the letter was too wide and was skipped by segmentation
    Anything else returns None (layout not recognised; use the raw text).
    """
    labels = [c.label for c in chars]
    if len(labels) == 8:
        d = labels[:2] + labels[3:]
    elif len(labels) == 7 and 2 in gaps:
        d = labels
    else:
        return None
    return f"{''.join(d[:2])} {LETTER} {''.join(d[2:5])} - {''.join(d[5:7])}"


def read_plate(plate_bgr: np.ndarray, classifier, cfg: SegmentConfig | None = None,
               min_confidence: float = 0.0) -> PlateResult:
    """Characters whose top probability is below `min_confidence` become '?'.

    Useful because the classifier only knows the classes it was trained on (by default the
    digits 1–9): a Persian letter or a 0 on the plate would otherwise be forced into a digit.
    """
    plate, ink, boxes, gaps = segment(plate_bgr, cfg)
    if not boxes:
        return PlateResult("", [], plate, ink)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    feats = np.stack([char_features(gray[b.y0:b.y1, b.x0:b.x1]) for b in boxes])
    proba = classifier.predict_proba(feats)
    chars, text = [], ""
    for i, (b, p) in enumerate(zip(boxes, proba)):
        if i in gaps:
            text += " "
        k = int(np.argmax(p))
        label = classifier.labels[k] if p[k] >= min_confidence else UNKNOWN
        chars.append(CharResult(b, label, float(p[k])))
        text += label
    formatted = format_iran_plate(chars, gaps)
    if formatted and len(chars) == 8:
        # the 3rd symbol is the plate letter: do not show the digit the model was forced to pick
        chars[2] = CharResult(chars[2].box, LETTER, chars[2].confidence)
        text = text[:2] + LETTER + text[3:] if " " not in text[:3] else text
    return PlateResult(text, chars, plate, ink, formatted)


def annotate(result: PlateResult) -> np.ndarray:
    """Plate image with boxes + a white strip underneath showing the text."""
    img = result.plate.copy()
    for c in result.chars:
        color = (0, 0, 255) if c.label == UNKNOWN else (0, 160, 0)
        cv2.rectangle(img, (c.box.x0, c.box.y0), (c.box.x1 - 1, c.box.y1 - 1), color, 1)
        cv2.putText(img, f"{c.label}", (c.box.x0 + 2, max(c.box.y0 - 2, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    strip = np.full((40, img.shape[1], 3), 255, np.uint8)
    shown = result.formatted or result.text
    cv2.putText(strip, "plate: " + shown, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (120, 0, 120), 2, cv2.LINE_AA)
    return np.vstack([img, strip])
