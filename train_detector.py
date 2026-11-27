import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import fiftyone as fo
import fiftyone.zoo as foz
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "data" / "open-images-targets"
MODEL_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"
CLASSES = ["Mobile phone", "Bottle", "Book", "Watch"]
SOURCE_DATASET = "Open Images V7"


def class_slug(label):
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def prepare_split(split, yolo_split, samples_per_class, refresh):
    if samples_per_class < 1:
        raise ValueError("Samples per class must be greater than zero.")

    collected = {}
    source_counts = Counter()
    curated = fo.Dataset()

    try:
        for label in CLASSES:
            dataset_name = (
                f"open-images-v7-{split}-{class_slug(label)}-{samples_per_class}"
            )
            if refresh and fo.dataset_exists(dataset_name):
                fo.delete_dataset(dataset_name)

            source = foz.load_zoo_dataset(
                "open-images-v7",
                split=split,
                label_types=["detections"],
                classes=[label],
                max_samples=samples_per_class,
                shuffle=True,
                seed=42,
                dataset_name=dataset_name,
            )

            for sample in source.iter_samples():
                labels = sample.get_field("ground_truth")
                if labels is None:
                    continue

                filepath = str(Path(sample.filepath).resolve())
                record = collected.setdefault(filepath, {})
                for detection in labels.detections:
                    if detection.label not in CLASSES:
                        continue

                    box = tuple(round(float(value), 6) for value in detection.bounding_box)
                    key = (detection.label, box)
                    if key not in record:
                        record[key] = fo.Detection(
                            label=detection.label,
                            bounding_box=list(detection.bounding_box),
                        )
                        source_counts[detection.label] += 1

        for filepath, detections in collected.items():
            curated.add_sample(
                fo.Sample(
                    filepath=filepath,
                    detections=fo.Detections(detections=list(detections.values())),
                )
            )

        missing = [label for label in CLASSES if source_counts[label] == 0]
        if missing:
            raise RuntimeError(
                f"No {yolo_split} examples were downloaded for: {', '.join(missing)}"
            )

        curated.export(
            export_dir=str(DATASET_DIR),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="detections",
            split=yolo_split,
            classes=CLASSES,
        )
    finally:
        curated.delete()

    print(f"{yolo_split}: {len(collected)} images")
    for label in CLASSES:
        print(f"  {label}: {source_counts[label]} boxes")


def write_dataset_config():
    dataset_root = DATASET_DIR.resolve().as_posix()
    names = "\n".join(
        f"  {index}: {json.dumps(label)}" for index, label in enumerate(CLASSES)
    )
    config = (
        f"path: {json.dumps(dataset_root)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"{names}\n"
    )
    config_path = DATASET_DIR / "target-objects.yaml"
    config_path.write_text(config, encoding="utf-8")
    return config_path


def prepare_dataset(args):
    if args.refresh_data and DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    prepare_split("train", "train", args.train_samples_per_class, args.refresh_data)
    prepare_split("validation", "val", args.val_samples_per_class, args.refresh_data)
    return write_dataset_config()


def train(args, config_path):
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(args.base_model)
    model.train(
        data=str(config_path),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch_size,
        device=device,
        workers=2,
        project=str(RUNS_DIR),
        name="open-images-targets",
        exist_ok=True,
        patience=8,
        cache=False,
    )

    best_model_path = RUNS_DIR / "open-images-targets" / "weights" / "best.pt"
    if not best_model_path.is_file():
        raise FileNotFoundError(f"Training did not produce {best_model_path}")

    best_model = YOLO(str(best_model_path))
    exported_model = best_model.export(
        format="onnx",
        imgsz=args.image_size,
        dynamic=False,
        simplify=False,
        nms=False,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODEL_DIR / "target-detector.onnx"
    shutil.copy2(exported_model, destination)

    (MODEL_DIR / "model-info.json").write_text(
        json.dumps(
            {
                "model": args.base_model,
                "dataset": SOURCE_DATASET,
                "classes": CLASSES,
                "output_class_count": len(CLASSES),
                "image_size": args.image_size,
                "epochs": args.epochs,
                "onnx_model": destination.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (MODEL_DIR / "model-config.json").write_text(
        json.dumps(
            {
                "ready": True,
                "model": destination.name,
                "classes": CLASSES,
                "outputClassCount": len(CLASSES),
                "targetClassIds": list(range(len(CLASSES))),
                "fineTuned": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Browser model exported to: {destination}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare an Open Images subset and train a browser-ready detector."
    )
    parser.add_argument("--train-samples-per-class", type=int, default=600)
    parser.add_argument("--val-samples-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-model", default="yolov8n-oiv7.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, or GPU index")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Redownload the selected Open Images samples.",
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Reuse an already prepared dataset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = DATASET_DIR / "target-objects.yaml"

    if not args.skip_data or not config_path.is_file():
        config_path = prepare_dataset(args)

    train(args, config_path)


if __name__ == "__main__":
    main()
