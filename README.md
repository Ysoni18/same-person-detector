# Same Person Detector

**Contributors:** [Ysoni18](https://github.com/Ysoni18) · [TDodhia-py](https://github.com/TDodhia-py)

Upload a face photo, pick a target person, and a fine-tuned ResNet50 estimates how likely it is that the photo shows that person.

**Live demo:** https://Ysoni18.github.io/same-person-detector/

The model runs in the visitor's browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so the site is fully static (no server or GPU, and it never sleeps), and uploaded photos never leave the visitor's device.

## How it works

1. **Training (Colab, GPU):** `notebooks/train.ipynb` fine-tunes one binary ResNet50 per target person ("is this person X?") with a weighted BCE loss and keeps the checkpoint with the best validation F1.
2. **Export:** the last notebook cell (`export_for_web.py`) converts each checkpoint to ONNX, quantizes it to int8 (about 4x smaller), and re-checks recall and false-positive rate on the test split so the website shows the deployed model's real numbers.
3. **Website:** `index.html` reads `models/models.json`, loads the selected model, applies the same preprocessing as training (224×224 resize, ImageNet normalization), and runs inference in WebAssembly.

## Results

| Target | Test recall | False-positive rate |
|---|---|---|
| _fill in from the export cell's output_ | | |

## Repo layout

```
index.html            # the website (served by GitHub Pages)
models/               # exported *.int8.onnx files + models.json
export_for_web.py     # notebook cell that produces models/
notebooks/train.ipynb # training notebook
```

## Run locally

```bash
python -m http.server 8000
# open http://localhost:8000  (opening index.html directly as a file won't work)
```

## Deploy

Push to GitHub, then **Settings → Pages → Deploy from a branch → `main` / root**.

The training images are not included in this repo.
