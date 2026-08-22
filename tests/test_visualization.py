import numpy as np
import tempfile
from pathlib import Path
from PIL import Image
from offroad_perception.visualization import (
    mask_to_color,
    draw_labels,
    build_dashboard,
    save_image_rgb,
    colorize_directory,
)


def test_draw_labels_and_dashboard():
    h, w = 100, 100
    camera_rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:80, 20:80] = 1  # Trees class

    color_mask_rgb = mask_to_color(mask)
    assert color_mask_rgb.shape == (h, w, 3)

    overlay_rgb = draw_labels(camera_rgb, mask, min_area=100)
    assert overlay_rgb.shape == (h, w, 3)

    dashboard_rgb = build_dashboard(camera_rgb, color_mask_rgb, overlay_rgb)
    assert dashboard_rgb.shape == (h, w * 3, 3)


def test_colorize_directory():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_dir = tmp_path / "masks"
        out_dir = tmp_path / "colored"
        in_dir.mkdir()

        # Save dummy mask image with raw value 600 (Flowers)
        raw_mask = np.full((50, 50), 600, dtype=np.uint16)
        Image.fromarray(raw_mask).save(in_dir / "mask1.png")

        colorize_directory(in_dir, out_dir)

        out_file = out_dir / "mask1.png"
        assert out_file.exists()

        colored_img = Image.open(out_file)
        assert colored_img.size == (50, 50)
        assert colored_img.mode == "RGB"
