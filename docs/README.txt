Raqam - patched demo files (18 Dec 2026, v2: both models in the browser)

Copy these five files into docs/ in the repo, replacing the old ones, then commit:
  engine.js        segmentation + preprocessing + CNN forward pass
  app.js           demo wiring (pad, photo, rendering, ONNX comparison)
  index.html       demo page markup
  styles.css       styles
  transfer.onnx    ResNet18, int8 QDQ, 11.3 MB (new file, upload it too)

Nothing else changes: model.json, model.bin, assets/ stay as they are.
onnxruntime-web is loaded from jsdelivr at 1.20.1 on demand; the 11.3 MB model
is only fetched when a visitor presses "Run the transfer model".

v2 changes on top of v1
  engine.js  (a) A small solid dot now survives the size gate, so Arabic zero
                 inside a line is read instead of dropped (her 11-digit photo
                 now gives 230876542255, 12 digits, matching the Python app).
                 Faint specks are still rejected: her 4-digit photo stays 8631.
             (b) New singleRow option: the pad is one number, digits ordered
                 left to right wherever they sit. Photos keep real rows.
  app.js     (c) The pad uses singleRow.
             (d) "Models compared" block: loads onnxruntime-web + transfer.onnx
                 on click, runs ResNet18 on the same 28x28 crops the CNN used,
                 and shows both readings with per-digit and mean confidence.
                 Input: /255, replicate to 3 channels, bilinear to 224
                 (align_corners false), ImageNet mean/std, NCHW float32.
  index.html (e) The comparison block and its button (disabled until a read).
  styles.css (f) Styles for the comparison rows.

v1 changes are listed in the previous README version: ink polarity from the
crop border instead of the minority side, maxAreaRatio for the pad, the
"Not sure" state below 85%, and the copy fixes.
