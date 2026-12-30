
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_grouped"

SPLITS = ["train", "valid", "test"]
THRESHOLD = 8

def calculate_phash(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Gagal membaca: {image_path}")

    # Resize menjadi 32 x 32
    resized = cv2.resize(image, (32, 32))

    # Transformasi DCT
    dct = cv2.dct(np.float32(resized))

    # Ambil blok frekuensi rendah 8 x 8
    low_freq = dct[:8, :8]

    # Median tanpa DC component
    median = np.median(low_freq.flatten()[1:])

    # Ubah menjadi bit hash
    bits = low_freq > median

    # Ubah bit menjadi string biner
    return bits.flatten()

def hamming_distance(hash1, hash2):
    return np.count_nonzero(hash1 != hash2)

# =========================
# AMBIL GAMBAR NON-VIDEO
# =========================

images = {}

for split in SPLITS:
    folder = DATASET / split / "images"

    images[split] = [
        img for img in folder.iterdir()
        if img.is_file() and not img.name.startswith("vlcsnap")
    ]

# =========================
# HITUNG HASH
# =========================

hashes = {}

for split in SPLITS:
    print(f"Memproses {split}...")

    for img_path in images[split]:
        try:
            hashes[(split, img_path.name)] = calculate_phash(img_path)
        except Exception as error:
            print(f"Gagal: {img_path.name} | {error}")

# =========================
# BANDINGKAN ANTAR-SUBSET
# =========================

print("\n===== CROSS-SPLIT SIMILARITY =====")

found = 0

for item1, item2 in combinations(hashes.items(), 2):
    (split1, name1), hash1 = item1
    (split2, name2), hash2 = item2

    if split1 == split2:
        continue

    distance = hamming_distance(hash1, hash2)

    if distance <= THRESHOLD:
        found += 1

        print("\nKandidat gambar mirip:")
        print(f"{split1}: {name1}")
        print(f"{split2}: {name2}")
        print(f"Hamming distance: {distance}")

print("\n===== SUMMARY =====")
print(f"Total gambar diperiksa: {len(hashes)}")
print(f"Total kandidat mirip: {found}")
print("Pemeriksaan selesai.")
