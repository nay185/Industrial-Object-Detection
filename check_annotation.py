
from ultralytics import YOLO
import cv2

model = YOLO(
    "runs/detect/runs/detect/bottle_defect_detection-2/weights/best.pt"
)

image_path = "dataset_split/test/images/vlcsnap-2023-06-22-12h12m04s122_png.rf.026808bc664cbf8af48152cb82431b65.jpg"

results = model.predict(
    source=image_path,
    conf=0.25,
    imgsz=416,
    device="cpu"
)

# Tampilkan prediksi model
predicted = results[0].plot()

cv2.imshow("Model Prediction", predicted)
cv2.waitKey(0)
cv2.destroyAllWindows()
