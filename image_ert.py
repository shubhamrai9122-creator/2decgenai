import argparse
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser(description="Open image files and show their details.")
parser.add_argument("image_paths", nargs="+", type=Path, help="Path or paths to image files")
args = parser.parse_args()

for image_path in args.image_paths:
    with Image.open(image_path) as image:
        image.load()
        print(f"{image_path}: {image.format}, {image.width}x{image.height}, {image.mode}")
