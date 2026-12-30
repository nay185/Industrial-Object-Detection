from ultralytics import YOLO

if __name__ == "__main__":
    # Load pretrained model
    model = YOLO("yolo11n.pt")

    # Training model
    results = model.train(
        data="dataset_split/data.yaml",
        epochs=30,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        patience=10,
        project="runs/detect",
        name="bottle_defect_detection"
    )