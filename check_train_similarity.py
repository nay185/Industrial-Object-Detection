from pathlib import Path
from PIL import Image, ImageChops, ImageStat

test_dir = Path("dataset_split/test/images")
train_dir = Path("dataset_split/train/images")

test_files = [
    test_dir / "6a00d83451b96069e200e553b8b8168834-800wi_jpg.rf.36c9e2c66ad54c82ebcee567a2b38d45.jpg",
    test_dir / "6a00d83451b96069e200e553b8b8168834-800wi_jpg.rf.f979e3e3b666c8db39727c962b0f59cb.jpg"
]

for test_file in test_files:
    test_img = Image.open(test_file).convert("RGB")
    matches = []

    for train_file in train_dir.glob("*"):
        try:
            train_img = Image.open(train_file).convert("RGB")
            train_img = train_img.resize(test_img.size)

            diff = ImageChops.difference(test_img, train_img)
            stat = ImageStat.Stat(diff)
            score = sum(stat.mean) / 3

            if score < 15:
                matches.append((score, train_file.name))

        except Exception:
            continue

    matches.sort()

    print(f"\nTEST IMAGE: {test_file.name}")
    print("Similar training images:")

    for score, name in matches[:10]:
        print(f"{score:.2f} | {name}")

    if not matches:
        print("No close match found.")