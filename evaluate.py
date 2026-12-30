
from ultralytics import YOLO

# Load trained model
model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

# Evaluate model on test dataset
metrics = model.val(
    data="dataset_split/data.yaml",
    split="test",
    imgsz=416,
    batch=4,
    device="cpu",
    plots=True
)

# Display evaluation metrics
print("\n===== EVALUATION RESULTS =====")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
