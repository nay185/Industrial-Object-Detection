
from pathlib import Path
import shutil

# =========================
# 1. PATH
# =========================

ROOT = Path(__file__).resolve().parent

SOURCE_IMAGES = ROOT / "dataset" / "train" / "images"
SOURCE_LABELS = ROOT / "dataset" / "train" / "labels"

OLD_SPLIT = ROOT / "dataset_split"
NEW_SPLIT = ROOT / "dataset_grouped"

# Jangan menimpa hasil split sebelumnya
if NEW_SPLIT.exists():
    raise FileExistsError(
        f"Folder {NEW_SPLIT} sudah ada. "
        "Hentikan proses agar data lama tidak tertimpa."
    )

# =========================
# 2. TENTUKAN SPLIT
# =========================

assignments = {
    "train": [],
    "valid": [],
    "test": []
}

# Daftar gambar sumber
source_files = sorted(
    p for p in SOURCE_IMAGES.iterdir()
    if p.is_file()
)

# Ambil pembagian non-video dari split lama
for split in ["train", "valid", "test"]:
    old_images = OLD_SPLIT / split / "images"

    for img in old_images.iterdir():
        if img.is_file() and not img.name.startswith("vlcsnap"):
            assignments[split].append(img.name)

# Atur kelompok video berdasarkan scene
for img in source_files:
    name = img.name

    if not name.startswith("vlcsnap"):
        continue

    if name.startswith("vlcsnap-2023-06-22-"):
        assignments["train"].append(name)

    elif (
        name.startswith("vlcsnap-2023-07-10-21h47")
        or name.startswith("vlcsnap-2023-07-10-21h48")
    ):
        assignments["valid"].append(name)

    elif (
        name.startswith("vlcsnap-2023-07-10-21h49")
        or name.startswith("vlcsnap-2023-07-10-21h50")
    ):
        assignments["test"].append(name)

    else:
        raise ValueError(f"Kelompok video belum ditentukan: {name}")

# =========================
# 3. VALIDASI SEBELUM COPY
# =========================

all_assigned = [
    name
    for files in assignments.values()
    for name in files
]

if len(all_assigned) != len(set(all_assigned)):
    raise ValueError("Ada gambar yang masuk lebih dari satu subset!")

source_names = {img.name for img in source_files}
assigned_names = set(all_assigned)

missing_assignments = source_names - assigned_names
unknown_assignments = assigned_names - source_names

if missing_assignments or unknown_assignments:
    raise ValueError(
        f"Gambar belum teralokasi: {missing_assignments}\n"
        f"Gambar tidak ditemukan di dataset asli: {unknown_assignments}"
    )

# Pastikan semua gambar punya label
missing_labels = []

for img in source_files:
    label = SOURCE_LABELS / f"{img.stem}.txt"

    if not label.exists():
        missing_labels.append(img.name)

if missing_labels:
    raise FileNotFoundError(
        f"Ada {len(missing_labels)} gambar tanpa label:\n"
        + "\n".join(missing_labels)
    )

# Pastikan jumlah sesuai rencana
expected = {
    "train": 183,
    "valid": 54,
    "test": 25
}

for split, expected_count in expected.items():
    actual = len(assignments[split])

    if actual != expected_count:
        raise ValueError(
            f"Jumlah {split} tidak sesuai: "
            f"{actual}, seharusnya {expected_count}"
        )

print("Validasi awal berhasil!")
print("Tidak ada gambar yang terlewat atau terduplikasi.")
print("Semua gambar memiliki file label.")

# =========================
# 4. COPY DATASET
# =========================

for split, filenames in assignments.items():
    image_dir = NEW_SPLIT / split / "images"
    label_dir = NEW_SPLIT / split / "labels"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        img = SOURCE_IMAGES / filename
        label = SOURCE_LABELS / f"{img.stem}.txt"

        shutil.copy2(img, image_dir / filename)
        shutil.copy2(label, label_dir / label.name)

    print(f"{split}: {len(filenames)} images copied")

# =========================
# 5. BUAT DATA.YAML
# =========================

yaml_content = f'''path: "{NEW_SPLIT.resolve().as_posix()}"

train: train/images
val: valid/images
test: test/images

nc: 5

names:
  0: cap
  1: crumbled
  2: label
  3: no-cap
  4: not-crumbled
'''

(NEW_SPLIT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

print("\nDataset grouped berhasil dibuat!")
print(f"Lokasi: {NEW_SPLIT}")
