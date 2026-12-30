from pathlib import Path
import random
import shutil

# Folder dataset
source = Path("dataset/train")
output = Path("dataset_split")

images = source / "images"
labels = source / "labels"

# Mengelompokkan gambar berdasarkan prefix
groups = {}

for img in images.iterdir():
    if img.is_file():
        prefix = img.name.split(".rf.")[0]
        groups.setdefault(prefix, []).append(img)

# Mengacak kelompok gambar
keys = list(groups.keys())
random.seed(42)
random.shuffle(keys)

# Pembagian 70:20:10
total = len(keys)
train_end = int(total * 0.7)
val_end = train_end + int(total * 0.2)

splits = {
    "train": keys[:train_end],
    "valid": keys[train_end:val_end],
    "test": keys[val_end:]
}

# Menyalin gambar dan label
for split, prefixes in splits.items():

    img_dir = output / split / "images"
    lbl_dir = output / split / "labels"

    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for prefix in prefixes:
        for img in groups[prefix]:

            label = labels / f"{img.stem}.txt"

            shutil.copy2(img, img_dir / img.name)

            if label.exists():
                shutil.copy2(label, lbl_dir / label.name)

            count += 1

    print(f"{split}: {count} images")

print("Dataset splitting completed!")