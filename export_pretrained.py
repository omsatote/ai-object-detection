import json
import shutil
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
CHECKPOINT = ROOT / "yolov8n-oiv7.pt"
TARGET_CLASSES = ["Mobile phone", "Bottle", "Book", "Watch"]
IMAGE_SIZE = 640


def main():
    model = YOLO(str(CHECKPOINT) if CHECKPOINT.is_file() else "yolov8n-oiv7.pt")
    names = model.names
    target_class_ids = []

    for label in TARGET_CLASSES:
        matching_ids = [class_id for class_id, name in names.items() if name == label]
        if len(matching_ids) != 1:
            raise ValueError(f"Expected one Open Images label for {label!r}.")
        target_class_ids.append(matching_ids[0])

    exported_model = model.export(
        format="onnx",
        imgsz=IMAGE_SIZE,
        dynamic=False,
        simplify=False,
        nms=False,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODEL_DIR / "target-detector.onnx"
    shutil.copy2(exported_model, destination)

    (MODEL_DIR / "model-config.json").write_text(
        json.dumps(
            {
                "ready": True,
                "model": destination.name,
                "classes": TARGET_CLASSES,
                "outputClassCount": len(names),
                "targetClassIds": target_class_ids,
                "fineTuned": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Exported Open Images V7 model to: {destination}")
    print("Target classes:", ", ".join(TARGET_CLASSES))


if __name__ == "__main__":
    main()
