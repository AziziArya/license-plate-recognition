# Results

All numbers come from this repository's code (`plate_reader.train` / `plate_reader.read`),
run on Linux CPU (Python 3.13, scikit-learn 1.9, TensorFlow 2.22).

## Dataset

The original project's character dataset: cropped Persian plate digits **۱–۹**
(9 classes, no ۰ and no letters), **3,101 images** of varying color, blur and lighting.
It was provided by a course instructor and is **not included** in this repository
(license unknown).

| class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| images | 350 | 403 | 346 | 328 | 349 | 300 | 303 | 345 | 377 |

## Character classification (held-out test set)

Stratified 80 / 20 split (`--seed 42`): 2,480 training and 621 test images.

| model | features | test accuracy | macro-F1 | errors / 621 |
|---|---|---|---|---|
| Logistic Regression | original (raw grayscale 8×32) | 0.9114 | – | 55 |
| Logistic Regression | **this repo** (Otsu + crop to ink, 8×32) | **0.9147** | 0.9145 | 53 |
| Keras MLP (40 epochs) | original (raw grayscale 8×32) | 0.9388 | – | 38 |
| Keras MLP (40 epochs) | **this repo** (Otsu + crop to ink, 8×32) | **0.9549** | 0.9543 | 28 |

Logistic Regression, 5-fold stratified cross-validation on all 3,101 images:
0.9142 ± 0.0075 (original features), 0.9097 ± 0.0098 (this repo's features); the
difference is within the noise. Larger inputs (16×32, 20×40) did not improve either model,
so the original 8×32 = 256 features were kept.

### MLP confusion matrix (rows = true, columns = predicted)

|   | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | recall |
|---|---|---|---|---|---|---|---|---|---|---|
| **1** | 70 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 |
| **2** | 0 | 77 | 1 | 0 | 1 | 0 | 2 | 0 | 0 | 0.951 |
| **3** | 1 | 1 | 63 | 3 | 0 | 0 | 0 | 0 | 1 | 0.913 |
| **4** | 1 | 1 | 1 | 61 | 0 | 0 | 0 | 0 | 2 | 0.924 |
| **5** | 0 | 0 | 0 | 0 | 68 | 2 | 0 | 0 | 0 | 0.971 |
| **6** | 0 | 1 | 0 | 2 | 1 | 56 | 0 | 0 | 0 | 0.933 |
| **7** | 1 | 1 | 0 | 0 | 1 | 0 | 57 | 1 | 0 | 0.934 |
| **8** | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 67 | 1 | 0.971 |
| **9** | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 74 | 0.987 |

The most frequent confusions are ۳ ↔ ۴ and ۴ / ۶ — digits whose shapes differ mainly in
small strokes that an 8×32 input partly loses.

## End-to-end on plate images

Four cropped plate images from the original project (not included; source unknown),
read with the MLP model:

| image | read (Iranian layout) | correct |
|---|---|---|
| plate 1 | `12 ? 365 - 11` | 7 / 7 digits |
| plate 2 | `52 ? 689 - 11` | 7 / 7 digits |
| plate 3 (same plate, framed photo) | `52 ? 689 - 11` | 7 / 7 digits |
| plate 4 | `12 ? 345 - 11` | 7 / 7 digits |

28 / 28 digits correct with both models. Four images is a functional check, **not** an
accuracy estimate for real-world plates.

## What does not work (yet)

- **Letters are not recognised.** The classifier only knows ۱–۹. When a plate is
  segmented into 8 symbols, the letter position is replaced by `?` using the standard
  Iranian layout; a letter on its own was otherwise read as a digit **with 100 % confidence**
  (`د` → ۵), so the confidence threshold alone does not catch it.
- **۰ is not a class** in the dataset, so a plate containing ۰ will be misread.
- Input must be an already-cropped plate image; there is no plate detector for whole-car
  photos.
