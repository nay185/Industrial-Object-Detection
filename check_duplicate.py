from pathlib import Path
from PIL import Image, ImageChops, ImageStat

image_dir = Path("dataset_split/test/images")

files = [
    image_dir / "6a00d83451b96069e200e553b8b8168834-800wi_jpg.rf.36c9e2c66ad54c82ebcee567a2b38d45.jpg",
    image_dir / "6a00d83451b96069e200e553b8b8168834-800wi_jpg.rf.f979e3e3b666c8db39727c962b0f59cb.jpg"
]

img1 = Image.open(files[0]).convert("RGB")
img2 = Image.open(files[1]).convert("RGB")

print("Image 1 size:", img1.size)
print("Image 2 size:", img2.size)

img2 = img2.resize(img1.size)

diff = ImageChops.difference(img1, img2)
stat = ImageStat.Stat(diff)

print("Mean pixel difference:", sum(stat.mean) / 3)