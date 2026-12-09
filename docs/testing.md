# Testing

## Automated tests (`pytest -q`)

20 tests, about 10–30 seconds on CPU. They use **synthetic** characters and plates drawn
with OpenCV's built-in font, so no dataset, image or display is needed.

| area | what is checked |
|---|---|
| features | vector length 256 and range 0–1; crop-to-ink makes features independent of position / padding |
| dataset | folder-per-class loading, labels, empty folder error, Persian (non-ASCII) Windows-style paths |
| segmentation | run finding, left-to-right character boxes, plate-frame lines removed (and that plain projection fails without it) |
| recognition | synthetic plates read exactly (Logistic Regression), unknown shapes become `?` with a confidence threshold |
| Iranian layout | 8 boxes → 3rd is the letter; 7 boxes + gap → letter was skipped; other counts → no layout |
| training CLI | report.json written, save → load → read works; Keras MLP trains and reloads |
| demo | the synthetic end-to-end demo reads all plates correctly |

## Checks on the real data

See [results.md](results.md): held-out accuracy on the original 3,101-image digit dataset
(Logistic Regression and MLP, original vs. new features, 5-fold CV for Logistic Regression)
and end-to-end reading of four sample plates (28 / 28 digits).

## Not tested

- Windows / macOS (written to be portable, e.g. non-ASCII paths are handled; not run there).
- `--show` windows (headless machine).
- Plates with ۰, other plate types (motorcycle, free-zone, taxi colors) and whole-car photos.
