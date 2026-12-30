
from ultralytics import YOLO
import cv2

model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

images = [
    "dataset_split/train/images/8wtjst88up_Medium_WW275057_jpg.rf.2c357056080e9e4af460cd844a37929c.jpg",
    "dataset_split/train/images/2c7pa0m_jpg.rf.2078fd2ab99e6be5dde4c151704eed76.jpg"
]

for image_path in images:
    results = model.predict(
        source=image_path,
        conf=0.50,
        imgsz=416,
        device="cpu"
    )

    print("\nGambar:", image_path)

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(f"{class_name}: {confidence:.3f}")

    annotated = results[0].plot()
    cv2.imshow("Crumbled Comparison", annotated)
    cv2.waitKey(0)

cv2.destroyAllWindows()
