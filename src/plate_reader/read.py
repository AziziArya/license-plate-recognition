"""Read one or more plate images.

    python -m plate_reader.read --model models/logreg plate.jpg [more.jpg ...] [--save out/] [--show]
"""
from __future__ import annotations

import argparse
import os

import cv2

from .dataset import read_image
from .models import load_classifier
from .recognize import annotate, read_plate
from .segment import SegmentConfig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Read plate text from cropped plate images")
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default="models/logreg", help="folder created by plate_reader.train")
    p.add_argument("--min-confidence", type=float, default=0.6,
                   help="characters below this probability are shown as '?' (default 0.6)")
    p.add_argument("--threshold", default="otsu", help="'otsu' or a fixed value like 64 (original)")
    p.add_argument("--save", help="folder for annotated images")
    p.add_argument("--show", action="store_true", help="open a window per image")
    a = p.parse_args(argv)

    clf = load_classifier(a.model)
    cfg = SegmentConfig(threshold=a.threshold if a.threshold == "otsu" else int(a.threshold))
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    for path in a.images:
        img = read_image(path)
        if img is None:
            print(f"{path}: cannot read image")
            continue
        res = read_plate(img, clf, cfg, a.min_confidence)
        detail = " ".join(f"{c.label}({c.confidence:.2f})" for c in res.chars)
        layout = f"   iran layout: {res.formatted}" if res.formatted else ""
        print(f"{path}: {res.text!r}{layout}   [{detail}]")
        vis = annotate(res)
        if a.save:
            cv2.imwrite(os.path.join(a.save, os.path.splitext(os.path.basename(path))[0] + "_read.png"), vis)
        if a.show:  # pragma: no cover - needs a display
            cv2.imshow(os.path.basename(path), vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
