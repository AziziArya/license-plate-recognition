<div align="center">

# 🚘 License Plate Recognition (Iranian plates)

**Read the digits of a cropped Iranian license plate** with classical computer vision: OpenCV column-projection
segmentation, then Logistic Regression or a small Keras MLP. Runs a synthetic demo without any dataset.

[![tests](https://github.com/AziziArya/license-plate-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/AziziArya/license-plate-recognition/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

<img src="docs/social-preview.png" alt="License Plate Recognition (Iranian plates) — overview" width="760">

</div>

## ✨ At a glance

| | |
|---|---|
| **Accuracy** | Keras MLP **95.5 %**, Logistic Regression 91.5 % on 621 held-out digit images |
| **Data** | 3,101 images of Persian plate digits ۱–۹ |
| **Try it** | `python -m plate_reader.demo` — synthetic end-to-end demo, no dataset needed |
| **Quality** | 20 unit tests |

> 🇮🇷 خلاصه‌ی فارسی در [انتهای همین فایل](#فارسی) آمده است.

## Results

On the original 3,101-image dataset of Persian plate digits ۱–۹ (held-out stratified 20 %, 621 images):

| model | test accuracy | errors |
|---|---|---|
| Logistic Regression | 91.5 % | 53 / 621 |
| Keras MLP | **95.5 %** | 28 / 621 |

On four sample plate images, all 28 digits were read correctly and the output followed the
Iranian plate layout (e.g. `52 ? 689 - 11`). Letters are **not** recognised — see
[Limitations](#limitations). Full details, confusion matrix and comparison with the original
notebook: [docs/results.md](docs/results.md).

## How it works

```
plate crop ─► resize 410×90 ─► gray + blur ─► Otsu threshold ─► erase frame lines
           ─► column projection (ink pixels per column)
           ─► runs 15–50 px wide = characters (wider runs = gap / letter)
           ─► trim each character vertically
           ─► Otsu + crop to ink + resize 8×32 = 256 features ─► classifier
           ─► text  +  Iranian layout "DD ? DDD - DD" when 7–8 symbols are found
```

| step | detail |
|---|---|
| Segmentation | vertical projection of the binarised plate; thresholds `line_threshold=5`, `min_width=15`, `max_width=50` (from the original project); plate-frame rows are erased first so a dark border does not merge all characters |
| Features | the same function prepares training images and plate crops: Otsu binarisation, crop to the ink, resize to 8×32, scale to 0–1 |
| Models | `logreg`: Logistic Regression · `mlp`: Dense 256 → BatchNorm → 128 → Dropout 0.3 → 64 → Dropout 0.2 → softmax, Adam, 40 epochs |
| Unknown symbols | `--min-confidence` turns low-probability characters into `?` |
| Plate layout | 8 symbols → the 3rd is the letter (`?`); 7 symbols with a gap after the 2nd → the letter was skipped |

### Changes compared with the original notebooks

- Training images and plate crops now go through **the same preprocessing** (the notebook
  trained on raw grayscale crops but classified thresholded + blurred crops).
- Plate-frame lines are removed before projection (a framed plate was read as one block).
- Proper stratified train / test split (one notebook trained Logistic Regression on all data
  and then tested on part of it).
- Iranian plate layout and `?` for the letter instead of a forced digit.
- Reusable package with train / read / demo commands, saved models with a JSON report, tests,
  and support for non-ASCII (Persian) file paths.

## Installation

Python 3.10+.

```bash
git clone https://github.com/AziziArya/license-plate-recognition.git
cd license-plate-recognition
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt      # TensorFlow is only needed for --model mlp
pip install -e .
```

## Usage

### 1. Try it without data

```bash
python -m plate_reader.demo --out demo_output
```

### 2. Train on your own character images

One folder per class; the folder name is the label (add `0/` or letter folders if you have them):

```
data/
  1/  *.jpg
  2/  *.jpg
  ...
  9/  *.jpg
```

```bash
python -m plate_reader.train --data data --model logreg --out models/logreg
python -m plate_reader.train --data data --model mlp    --out models/mlp
```

Each output folder holds the model, `classifier.json` (labels) and `report.json`
(class counts, held-out accuracy, macro-F1, confusion matrix).

### 3. Read plates

```bash
python -m plate_reader.read --model models/mlp plate1.jpg plate2.jpg --save output/
# plate1.jpg: '52?68911'   iran layout: 52 ? 689 - 11   [5(1.00) 2(0.81) ...]
```

Options: `--min-confidence 0.6` (default), `--threshold 64` to use the original fixed
threshold instead of Otsu, `--show` to open a window per image.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

20 tests on synthetic data (no dataset needed). See [docs/testing.md](docs/testing.md).

## Project structure

```
src/plate_reader/
  features.py    character → 256-feature vector (shared by training and reading)
  segment.py     plate preprocessing, frame-line removal, projection segmentation
  dataset.py     folder-per-class loader (non-ASCII paths supported)
  models.py      Logistic Regression and Keras MLP with save / load
  recognize.py   read_plate(), Iranian layout, annotated output image
  train.py       training CLI + held-out report
  read.py        reading CLI
  synthetic.py   synthetic characters / plates for tests and the demo
  demo.py        end-to-end demo without data
tests/           pytest suite
docs/            results.md, testing.md, demo image
```

## Limitations

- **Letters are not recognised** — the training data contains only the digits ۱–۹. The letter
  is located through the plate layout and shown as `?`; on its own the model would read it as
  a digit, sometimes with 100 % confidence.
- **No ۰ class** in the training data; plates containing ۰ will be misread.
- **Needs a cropped plate image.** There is no plate detection on whole-car photos.
- The four-plate end-to-end check is a functional test, not a real-world accuracy figure.
- The training dataset (provided by a course instructor) and the sample plate images are not
  included because their license is unknown; no trained model is committed either.

## 👤 Author

**Arya Azizi** — AI & ML engineer · [aryahub.ir](https://aryahub.ir) · [GitHub](https://github.com/AziziArya)

If this project is useful to you, a ⭐ helps others find it.

## License

Code: [MIT](LICENSE) © Arya Azizi. OpenCV, TensorFlow/Keras (Apache-2.0), scikit-learn and NumPy (BSD-3-Clause) keep their own licenses.

---

<a id="فارسی"></a>

## فارسی

**سیستم تشخیص و خواندن پلاک خودرو.** این پروژه تصویر برش‌خورده‌ی پلاک را می‌گیرد، با
پروجکشن ستونی کاراکترها را جدا می‌کند و هر کاراکتر را با Logistic Regression یا شبکه‌ی عصبی
Keras تشخیص می‌دهد.

- **نتیجه:** روی دیتاست اصلی پروژه (۳,۱۰۱ تصویر از رقم‌های ۱ تا ۹ پلاک)، روی ۲۰٪ داده‌ی
  کنارگذاشته‌شده، Logistic Regression به دقت **91.5٪** و شبکه‌ی عصبی به **95.5٪** رسید. روی ۴
  تصویر نمونه‌ی پلاک هم هر ۲۸ رقم درست خوانده شد.
- **دمو بدون داده:** `python -m plate_reader.demo`
- **آموزش:** `python -m plate_reader.train --data data --model mlp`
- **خواندن پلاک:** `python -m plate_reader.read --model models/mlp plate.jpg`
- **تست:** `pytest -q` (۲۰ تست)
- **محدودیت‌ها:** حرف پلاک تشخیص داده نمی‌شود و با `?` نشان داده می‌شود. رقم ۰ در داده نیست.
  ورودی باید تصویر برش‌خورده‌ی پلاک باشد، نه عکس کامل خودرو. دیتاست و عکس‌های نمونه به‌خاطر
  نامعلوم بودن مجوز داخل ریپو نیستند.
