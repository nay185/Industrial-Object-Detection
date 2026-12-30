
from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

for conf in [0.25, 0.50]:
    print(f"\n===== CONFIDENCE THRESHOLD: {conf} =====")

    metrics = model.val(
        data="dataset_split/data.yaml",
        split="test",
        imgsz=416,
        batch=4,
        device="cpu",
        conf=conf,
        plots=False
    )

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
