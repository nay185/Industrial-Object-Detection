
from pathlib import Path
from PIL import Image, ImageDraw
import math

folders = {
    "TRAIN": Path("dataset_split/train/images"),
    "TEST": Path("dataset_split/test/images")
}

files = []

for split, folder in folders.items():
    for path in sorted(folder.glob("vlcsnap-2023-06-22-12h50*.jpg")):
        files.append((split, path))

thumb_w, thumb_h = 240, 240
label_h = 30
columns = 4
rows = math.ceil(len(files) / columns)

sheet = Image.new(
    "RGB",
    (columns * thumb_w, rows * (thumb_h + label_h)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, (split, path) in enumerate(files):
    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb_w, thumb_h))

    x = (i % columns) * thumb_w
    y = (i // columns) * (thumb_h + label_h)

    sheet.paste(img, (x, y))
    draw.text(
        (x + 5, y + thumb_h + 5),
        f"{split} | {path.stem[:25]}",
        fill="black"
    )

sheet.save("video_frames_comparison.jpg")
print(f"Total gambar: {len(files)}")
print("Hasil disimpan: video_frames_comparison.jpg")
