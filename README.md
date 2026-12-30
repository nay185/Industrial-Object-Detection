# Industrial Object Detection

An object detection project using YOLO11n to identify bottle conditions in industrial environments.

## Classes

The model detects five classes:
- cap
- crumbled
- label
- no-cap
- not-crumbled

## Dataset

The project uses 262 images with a group-based split:
- Train: 183 images
- Validation: 54 images
- Test: 25 images

The dataset is not included in this repository.

## Experiments

Two models were evaluated using the same grouped test set:
1. A model trained with the original random split.
2. A model trained with the grouped split.

See `results/experiment_comparison.md` for the evaluation results.

## Tools

- Python
- Ultralytics YOLO11n
- OpenCV

## Project Status

This project is still under development.
