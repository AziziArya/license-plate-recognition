"""Tests run on synthetic data only (no third-party dataset or image needed)."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import pytest

from plate_reader import demo
from plate_reader.dataset import load_folder_dataset, read_image
from plate_reader.features import N_FEATURES, char_features, crop_to_ink
from plate_reader.models import load_classifier, make_classifier
from plate_reader.recognize import UNKNOWN, annotate, read_plate
from plate_reader.segment import SegmentConfig, find_runs, remove_frame_lines, segment
from plate_reader.synthetic import draw_char, draw_plate, make_dataset
from plate_reader.train import train


@pytest.fixture(scope="module")
def digits(tmp_path_factory):
    return make_dataset(str(tmp_path_factory.mktemp("digits")), per_class=40, seed=1)


@pytest.fixture(scope="module")
def logreg(digits):
    X, y, _ = load_folder_dataset(digits)
    return make_classifier("logreg").fit(X, y)


# ---------------------------------------------------------------- features / dataset
def test_char_features_shape_range_and_crop():
    rng = np.random.default_rng(0)
    f = char_features(draw_char("7", rng))
    assert f.shape == (N_FEATURES,) and f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1
    bw = np.zeros((20, 20), np.uint8)
    bw[5:10, 8:12] = 255
    assert crop_to_ink(bw, pad=0).shape == (5, 4)


def test_features_do_not_depend_on_position_or_size():
    """Cropping to the ink makes a glyph and a shifted, padded copy give the same features."""
    rng = np.random.default_rng(3)
    g = draw_char("4", rng)
    padded = cv2.copyMakeBorder(g, 10, 4, 15, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    assert np.abs(char_features(g) - char_features(padded)).mean() < 0.05


def test_load_folder_dataset(digits, tmp_path):
    X, y, labels = load_folder_dataset(digits)
    assert labels == list("123456789") and X.shape == (9 * 40, N_FEATURES) and len(y) == 9 * 40
    with pytest.raises(FileNotFoundError):
        load_folder_dataset(str(tmp_path))


def test_read_image_non_ascii_path(tmp_path):
    folder = tmp_path / "پلاک"
    folder.mkdir()
    path = folder / "تست.png"
    ok, buf = cv2.imencode(".png", np.full((10, 10, 3), 128, np.uint8))
    buf.tofile(str(path))
    assert read_image(str(path)).shape == (10, 10, 3)


# ---------------------------------------------------------------- segmentation
def test_find_runs():
    prof = np.array([0, 6, 7, 0, 0, 9, 9, 9, 0, 6])
    assert find_runs(prof, 5) == [(1, 3), (5, 8), (9, 10)]


def test_frame_lines_are_removed():
    ink = np.zeros((90, 410), np.uint8)
    ink[0:3, :] = 255            # top border
    ink[20:70, 50:80] = 255      # a character
    out = remove_frame_lines(ink)
    assert out[0:3].sum() == 0 and out[20:70, 50:80].all()


def test_segment_counts_characters():
    _, _, boxes, _ = segment(draw_plate("1234567", seed=2))
    assert len(boxes) == 7
    assert all(b.x0 < n.x0 for b, n in zip(boxes, boxes[1:]))   # left to right


def test_segment_with_border_frame():
    plate = draw_plate("246813", seed=4)
    cv2.rectangle(plate, (0, 0), (409, 89), (0, 0, 0), 3)        # thick dark frame
    _, _, boxes, _ = segment(plate)
    assert len(boxes) == 6
    _, _, boxes_nofix, _ = segment(plate, SegmentConfig(remove_lines=False))
    assert len(boxes_nofix) != 6                                  # the frame breaks plain projection


# ---------------------------------------------------------------- models / end-to-end
@pytest.mark.parametrize("text", ["1234567", "97531", "2468"])
def test_read_plate_logreg(logreg, text):
    res = read_plate(draw_plate(text, seed=len(text)), logreg)
    assert res.text == text
    assert annotate(res).shape[0] == 90 + 40


def test_unknown_character_marked(logreg):
    """A shape the model never saw (a filled square) must come out as '?' with a threshold."""
    plate = draw_plate("12", seed=5)
    cv2.rectangle(plate, (300, 20), (335, 70), (0, 0, 0), -1)
    low = read_plate(plate, logreg, min_confidence=0.0).text
    high = read_plate(plate, logreg, min_confidence=0.999).text
    assert len(low) == 3 and UNKNOWN not in low
    assert UNKNOWN in high


def test_train_cli_logreg_and_reload(digits, tmp_path):
    out = str(tmp_path / "m")
    report = train(digits, "logreg", out, verbose=False)
    assert report["test"]["accuracy"] > 0.9 and report["test_size"] == 72
    saved = json.load(open(os.path.join(out, "report.json"), encoding="utf-8"))
    assert saved["test"]["labels"] == list("123456789")
    clf = load_classifier(out)
    assert read_plate(draw_plate("8642", seed=9), clf).text == "8642"


def test_mlp_trains_and_reloads(digits, tmp_path):
    out = str(tmp_path / "mlp")
    report = train(digits, "mlp", out, epochs=15, verbose=False)
    assert report["test"]["accuracy"] > 0.8
    clf = load_classifier(out)
    p = clf.predict_proba(np.zeros((2, N_FEATURES), np.float32))
    assert p.shape == (2, 9) and np.allclose(p.sum(axis=1), 1, atol=1e-4)


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        make_classifier("svm")


def test_demo_runs(tmp_path):
    results = demo.run(str(tmp_path))
    assert all(expected == got for expected, got in results)
    assert os.path.exists(tmp_path / "plate_1.png")


# ---------------------------------------------------------------- Iranian plate layout
def _chars(labels):
    from plate_reader.recognize import CharResult
    from plate_reader.segment import CharBox

    return [CharResult(CharBox(i * 40, i * 40 + 30, 10, 80), lab, 1.0) for i, lab in enumerate(labels)]


def test_iran_layout_eight_boxes_letter_in_third_position():
    from plate_reader.recognize import format_iran_plate

    assert format_iran_plate(_chars("52568911"), gaps=[]) == "52 ? 689 - 11"


def test_iran_layout_seven_boxes_letter_skipped_as_gap():
    from plate_reader.recognize import format_iran_plate

    assert format_iran_plate(_chars("1236511"), gaps=[2]) == "12 ? 365 - 11"


def test_iran_layout_not_applied_to_other_counts():
    from plate_reader.recognize import format_iran_plate

    assert format_iran_plate(_chars("12345"), gaps=[]) is None
    assert format_iran_plate(_chars("1234567"), gaps=[]) is None


def test_read_plate_marks_letter_box(logreg):
    res = read_plate(draw_plate("12345678", seed=11), logreg)
    assert res.formatted == "12 ? 456 - 78"
    assert res.chars[2].label == "?" and res.text == "12?45678"
