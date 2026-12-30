# Experiment Comparison

## Project
Industrial Object Detection using YOLO11n.

## Dataset
- Original images: 262
- Classes: 5
- Grouped split:
  - Train: 183 images
  - Validation: 54 images
  - Test: 25 images

## Experiment 1: Random-Split Trained Model

The first model was trained using the original random split.

The trained model was subsequently evaluated on the grouped test set.

Test metrics:
- Precision: 0.711
- Recall: 0.550
- mAP50: 0.578
- mAP50-95: 0.407

## Experiment 2: Grouped-Split Trained Model

The second model was trained using the group-based dataset split to reduce potential visual leakage between video frames from the same scene.

It was evaluated on the same grouped test set.

Test metrics:
- Precision: 0.925
- Recall: 0.350
- mAP50: 0.338
- mAP50-95: 0.268

## Observations

- The grouped-split trained model achieved higher precision but lower recall.
- Overall mAP decreased compared with the first model.
- The model struggled to detect crumbled and no-cap objects in the grouped test set.
- The label class achieved relatively strong detection performance.
- The test set contains only two instances each for crumbled and no-cap, limiting the reliability of per-class evaluation.

## Current Status

The project is still under development.

Further work:
- Visual annotation audit.
- Dataset quality inspection.
- Model improvement and additional experiments.
- Final evaluation and documentation.
