
from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

metrics = model.val(
    data="dataset_grouped/data.yaml",
    split="test",
    imgsz=416,
    batch=4,
    device="cpu",
    plots=True
)

print("\n===== GROUPED TEST RESULTS =====")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
