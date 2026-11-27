# AI Object Detection

Browser-based live object detection for **Mobile phone, Bottle, Book, and Watch**.
Video stays in the browser. It uses a YOLOv8 model pretrained on Open Images V7,
which has dedicated labels for all four targets, and runs an exported ONNX model
in the browser.

The ready-to-use model is included at `models/target-detector.onnx`; no training
dependencies are needed to run the app.

## Run the browser app

The browser requires camera access from `localhost` or a secure HTTPS origin.

1. Start a local server from the project folder:

   ```powershell
   py -m http.server 8000
   ```

2. Open [http://localhost:8000](http://localhost:8000), allow camera access, and
   select **Start detection**.

If `models/target-detector.onnx` has not yet been exported, the app uses
COCO-SSD as a fallback and reports that in the model panel.

## Regenerate the browser model

This is only needed if you want to rebuild the included model. It requires
Python 3.11 and an internet connection, downloads the 6.9 MB pretrained
checkpoint, and exports the target detector to ONNX:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-train.txt
.\.venv\Scripts\python export_pretrained.py
```

Then run the browser app as above. The exported model detects the four selected
classes from Open Images V7; it is pretrained, not fine-tuned on personal images.

## Optional fine-tuning

- `train_detector.py` can fine-tune the checkpoint on selected Open Images V7
  samples and re-export the browser model. It defaults to up to 600 training
  and 150 validation images per class, 20 epochs, and a batch size of 4.
- The dataset loader may download multiple GB of annotations and images. A GPU
  is recommended; the script uses CPU if CUDA is unavailable.
- Adjust sample counts, training duration, and batch size with
  `--train-samples-per-class`, `--val-samples-per-class`, `--epochs`, and
  `--batch-size`. Use `--skip-data` to reuse an already prepared dataset.

## Data and model notes

- Open Images V7 has bounding-box labels for **Mobile phone**, **Bottle**,
  **Book**, and **Watch**. Its images are listed under CC BY 2.0 and annotations
  under CC BY 4.0; review the [dataset page](https://storage.googleapis.com/openimages/web/download_v7.html)
  and its attribution terms before redistribution.
- Dataset downloads and training outputs are kept out of Git by `.gitignore`.
- The project and Ultralytics-based model are licensed under AGPL-3.0. See
  [LICENSE](./LICENSE) and the [Ultralytics license terms](https://www.ultralytics.com/license).
- The browser loads ONNX Runtime Web and ml5.js from CDNs; an internet connection
  is required.
