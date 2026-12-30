from pathlib import Path
import cv2
import random
import numpy as np

BASE = Path("dataset_grouped")
OUTPUT = Path("annotation_audit")
OUTPUT.mkdir(exist_ok=True)

TARGETS = {
    1: "crumbled",
    3: "no-cap",
    4: "not-crumbled"
}

SPLITS = ["train", "valid", "test"]
CLASS_NAMES = {
    0: "cap",
    1: "crumbled",
    2: "label",
    3: "no-cap",
    4: "not-crumbled"
}

random.seed(42)

for target_id, target_name in TARGETS.items():
    tiles = []

    for split in SPLITS:
        image_dir = BASE / split / "images"
        label_dir = BASE / split / "labels"

        candidates = []

        for label_file in label_dir.glob("*.txt"):
            lines = label_file.read_text().splitlines()
            target_boxes = []

            for line in lines:
                values = line.split()
                if len(values) != 5:
                    continue

                class_id = int(values[0])

                if class_id == target_id:
                    target_boxes.append([float(x) for x in values[1:]])

            if target_boxes:
                candidates.append((label_file, target_boxes))

        selected = random.sample(
            candidates, min(6, len(candidates))
        )

        for label_file, boxes in selected:
            image_path = image_dir / (label_file.stem + ".jpg")

            if not image_path.exists():
                for ext in [".png", ".jpeg", ".webp"]:
                    candidate = image_dir / (label_file.stem + ext)
                    if candidate.exists():
                        image_path = candidate
                        break

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            h, w = image.shape[:2]

            for box in boxes:
                xc, yc, bw, bh = box

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(
                    image, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                cv2.putText(
                    image, target_name,
                    (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2
                )

            scale = min(360 / w, 230 / h)
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale))
            )

            tile = np.full((280, 380, 3), 245, dtype=np.uint8)

            ih, iw = image.shape[:2]
            x_offset = (380 - iw) // 2
            y_offset = 35 + (230 - ih) // 2

            tile[y_offset:y_offset+ih, x_offset:x_offset+iw] = image

            cv2.putText(
                tile, split.upper(),
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (30, 30, 30), 2
            )

            tiles.append(tile)

    if not tiles:
        print(f"Tidak ada sampel untuk {target_name}")
        continue

    columns = 3
    rows = (len(tiles) + columns - 1) // columns

    sheet = np.full(
        (rows * 280, columns * 380, 3),
        230, dtype=np.uint8
    )

    for i, tile in enumerate(tiles):
        r = i // columns
        c = i % columns
        sheet[
            r*280:(r+1)*280,
            c*380:(c+1)*380
        ] = tile

    output_path = OUTPUT / f"{target_name}_samples.jpg"
    cv2.imwrite(str(output_path), sheet)

    print(f"{target_name}: {len(tiles)} gambar")
    print(f"Saved: {output_path}")

print("\nAUDIT VISUAL SELESAI")
