# AI Engineering Project: Browser-Based Object Detection

An end-to-end computer vision project that detects **mobile phones, bottles,
books, and watches** from a live camera feed. The static web app runs inference
in the browser with ONNX Runtime Web, draws bounding boxes over the camera
image, and provides controls for detection frequency and confidence.

The project brings together a pretrained object-detection model, an optional
data preparation and fine-tuning pipeline, model export, and browser inference.
The model included in this repository is pretrained on Open Images V7; it has
**not** been fine-tuned specifically for this project.

## Project overview

| Area | Details |
| --- | --- |
| Project type | AI engineering / computer vision |
| Task | Real-time object detection with bounding boxes |
| Target classes | Mobile phone, Bottle, Book, Watch |
| Base model | YOLOv8n pretrained on Open Images V7 |
| Browser model | ONNX, 640 × 640 input |
| Inference runtime | ONNX Runtime Web; WebGPU when available, otherwise WASM |
| App architecture | Static HTML, CSS, and JavaScript; no application server |
| Current model status | Pretrained; not fine-tuned; validation subset results below |

### Detection architecture

![Diagram of the browser object-detection pipeline](assets/ai-detection-pipeline.svg)

## What the project does

- Requests camera access in the browser and displays a live video preview.
- Runs the included ONNX object detector locally in the browser.
- Shows labels, confidence scores, bounding boxes, and a detected-object count.
- Lets you start or stop detection, adjust the inference rate from 1–30 FPS,
  and set the confidence threshold from 10–90%.
- Reads class names and output-channel mappings from
  `models/model-config.json`.
- Includes a COCO-SSD fallback if the ONNX model cannot be loaded. That
  fallback can detect phones, bottles, and books, but **not watches**.

Camera frames are processed in the browser and are not uploaded by this app.
The page does load ONNX Runtime Web and ml5.js from public CDNs, so an internet
connection is required unless you change the app to host those libraries
locally.

## AI engineering workflow

The inference path is:

1. **Capture:** The browser obtains video through `getUserMedia` (video only).
2. **Prepare:** Each inference frame is resized with aspect ratio preserved,
   letterboxed to 640 × 640, converted to RGB float values, and arranged as a
   model input tensor.
3. **Infer:** ONNX Runtime Web runs the exported detector. The app requests
   WebGPU when exposed by the browser and retains WASM as a fallback provider.
4. **Decode:** The app reads the configured class channels for the four target
   labels, filters predictions by confidence, and maps boxes back to the
   camera-frame coordinates.
5. **Suppress duplicates:** Class-aware non-maximum suppression removes
   overlapping duplicate boxes.
6. **Present:** The canvas displays the live frame and detection overlays.

The optional model-building workflow uses FiftyOne to prepare Open Images V7
bounding-box samples, Ultralytics to fine-tune the base model, and ONNX export
to create a browser-ready model.

## Run the app

### Requirements

- A modern browser with camera access.
- Python 3 for the local static-file server.
- Internet access to load the browser inference libraries from their CDNs.

### Start locally

From the project directory, run:

```powershell
py -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000), allow camera permission,
wait for the detector to load, and select **Start detection**. The browser only
allows camera access on `localhost` or a secure HTTPS origin.

The ready-to-use model is already included at
`models/target-detector.onnx`; training packages are not required to run the
app. Detection starts only after you press the button. The camera preview can
be active while detection is stopped.

## Model and accuracy notes

The bundled model is a YOLOv8n checkpoint pretrained on Open Images V7 and
exported to ONNX. The Open Images model has 601 output classes; the app uses
the configured output indices for the four selected labels. This is a
pretrained general-purpose model, not a model fine-tuned on this project's
camera conditions or a user-provided dataset.

Detection quality depends on lighting, object size, occlusion, camera quality,
and the model's training data. The confidence slider controls which predictions
are displayed; changing it does not improve the model's underlying accuracy.

### Open Images V7 validation snapshot

The bundled ONNX model was evaluated on a small, labeled subset of the
Open Images V7 **validation** split. Up to 100 images were requested for each
target class (sampling seed 42); overlapping samples were merged, giving
324 unique images and 1,194 labeled target boxes. The detector was evaluated at
640 × 640 with class-aware NMS at IoU 0.45, using Ultralytics 8.4.220 and
ONNX Runtime 1.32.0 on CPU.

For object detection, **AP@0.50** (average precision at a box intersection-over-
union threshold of 0.50) is more informative than a single generic “accuracy”
percentage. The chart reports AP@0.50 for each class and the four-class mean.

![Bar chart of average precision at IoU 0.50 for the four target classes](assets/accuracy-open-images-v7.svg)

| Class | Images with labels | Labeled boxes | AP@0.50 | AP@0.50:0.95 |
| --- | ---: | ---: | ---: | ---: |
| Book | 95 | 720 | 31.2% | 18.4% |
| Bottle | 100 | 305 | 28.6% | 20.7% |
| Mobile phone | 100 | 138 | 80.5% | 70.7% |
| Watch | 29 | 31 | 59.1% | 47.9% |
| **Mean** | **324 unique images** | **1,194** | **49.8% mAP** | **39.5% mAP** |

The same validation run reported overall precision of 55.5% and recall of
47.4%. Full metric values and evaluation settings are in
[`assets/open-images-validation-metrics.json`](assets/open-images-validation-metrics.json).
The watch result is based on only 31 labeled boxes, so it is especially
uncertain. Treat all results as an initial subset measurement, not a guarantee
of real-world performance or a broad independent benchmark. The model remains
pretrained and was not fine-tuned on this subset.

If the ONNX detector is unavailable, the app attempts to load ml5.js
COCO-SSD as a fallback. The fallback covers only mobile phones, bottles, and
books, and its behavior and performance may differ from the bundled model.

## Optional: regenerate the pretrained ONNX model

This step is only needed if you want to rebuild the included export. It requires
Python 3.11 and downloads the pretrained checkpoint if it is not already in the
project directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-train.txt
.\.venv\Scripts\python export_pretrained.py
```

The script exports the model to `models/target-detector.onnx` and updates
`models/model-config.json`. The generated root checkpoint and intermediate
exports are ignored by Git; the ready-to-use detector in `models/` is tracked.

## Optional: fine-tune on Open Images V7

`train_detector.py` can prepare a target-class dataset, fine-tune the base
checkpoint, and export a replacement ONNX model.

```powershell
.\.venv\Scripts\python train_detector.py
```

Defaults:

| Option | Default |
| --- | ---: |
| Training images requested per class | 600 |
| Validation images requested per class | 150 |
| Epochs | 20 |
| Image size | 640 |
| Batch size | 4 |
| Device | `auto` (CUDA GPU if available, otherwise CPU) |

You can change these settings with command-line options:

```powershell
.\.venv\Scripts\python train_detector.py `
  --train-samples-per-class 600 `
  --val-samples-per-class 150 `
  --epochs 20 `
  --image-size 640 `
  --batch-size 4 `
  --device auto
```

- Use `--skip-data` to reuse an already prepared dataset.
- Use `--refresh-data` to remove and download the selected dataset again.
- Use `--base-model PATH_OR_NAME` to select a different base checkpoint.
- Use `--device cpu` or `--device 0` to explicitly select CPU or GPU 0.

Dataset preparation may require substantial disk space and download multiple
gigabytes of Open Images annotations and images. Confirm the download has
completed and inspect the resulting dataset before training. Training outputs
and downloaded data are excluded from Git. The repository currently contains
the optional training workflow, but the bundled model has **not** been
fine-tuned with it.

## Repository layout

```text
.
├── index.html                 # App markup and browser-library CDN references
├── style.css                  # Responsive interface styling
├── video.js                   # Camera, model loading, inference, and overlays
├── assets/
│   ├── ai-detection-pipeline.svg
│   ├── accuracy-open-images-v7.svg
│   └── open-images-validation-metrics.json
├── models/
│   ├── model-config.json      # Class mapping and model metadata
│   └── target-detector.onnx   # Browser-ready pretrained detector
├── export_pretrained.py       # Export the pretrained Open Images model
├── train_detector.py          # Optional data preparation and fine-tuning
├── requirements-train.txt     # Python training/export dependencies
├── LICENSE                    # AGPL-3.0
└── README.md
```

## Data, dependencies, and licensing

- The project is distributed under the **GNU Affero General Public License
  v3.0**. See [LICENSE](./LICENSE).
- The training workflow uses the [Open Images V7 dataset](https://storage.googleapis.com/openimages/web/download_v7.html).
  Open Images lists its images under CC BY 2.0 and annotations under CC BY 4.0;
  review the dataset's current attribution terms before redistributing data.
- The model and training workflow use Ultralytics. Review the
  [Ultralytics license information](https://www.ultralytics.com/license) before
  using or distributing derivative models.
- Browser libraries are loaded from jsDelivr and unpkg CDNs. Their availability
  and third-party terms are separate from this repository's license.

## Future engineering improvements

- Fine-tune the detector and publish validation metrics on a held-out dataset.
- Add representative evaluation images and a repeatable accuracy benchmark.
- Improve dataset acquisition resilience and document storage requirements.
- Offer an offline deployment option by bundling browser runtime assets.
- Test browser performance and model quality across desktop and mobile devices.

## Contributing

Issues and pull requests are welcome. When reporting detection problems, include
the browser and device type, whether the app used the ONNX model or fallback,
the confidence setting, and a description of the lighting and object
conditions. Avoid posting private images unless you have permission to share
them.
