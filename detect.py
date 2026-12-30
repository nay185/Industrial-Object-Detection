
from ultralytics import YOLO
import cv2
from pathlib import Path

# Load trained model
model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

# Ambil 5 gambar pertama dari folder test
test_folder = Path("dataset_split/test/images")
image_paths = sorted(test_folder.glob("*.jpg"))[:5]

print(f"Jumlah gambar yang diuji: {len(image_paths)}")

# Object detection
results = model.predict(
    source=[str(path) for path in image_paths],
    conf=0.25,
    imgsz=416,
    device="cpu"
)

# Display detection results
for i, result in enumerate(results):
    print(f"\nGambar {i+1}: {Path(result.path).name}")

    image = result.plot()

    cv2.imshow("Bottle Defect Detection", image)
    cv2.waitKey(0)

cv2.destroyAllWindows()
