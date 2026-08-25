import cv2
import numpy as np
import os
from pathlib import Path

from offroad_terrain_perception import mask_to_color

# Input folder containing image files
input_folder = "."
# Output folder for colorized images
output_folder = os.path.join(input_folder, "colorized")

os.makedirs(output_folder, exist_ok=True)

image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
image_files = [f for f in Path(input_folder).iterdir() 
               if f.is_file() and f.suffix.lower() in image_extensions]

print(f"Found {len(image_files)} image files to process")

for image_file in sorted(image_files):
    print(f"Processing: {image_file.name}")
    im = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
    if im is None:
        print(f"  Skipped: Could not read {image_file.name}")
        continue
    
    if im.ndim == 2:
        colorized = mask_to_color(im)
        colorized_bgr = cv2.cvtColor(colorized, cv2.COLOR_RGB2BGR)
    else:
        colorized_bgr = im

    output_path = os.path.join(output_folder, f"{image_file.stem}.png")
    cv2.imwrite(output_path, colorized_bgr)
    print(f"  Saved: {output_path}")

print(f"\nProcessing complete! Colorized images saved to: {output_folder}")
