"""
Tests for INT8 Entropy Calibrator routine.
"""

import os
import tempfile
import torch
import numpy as np
from PIL import Image
from trt_exporter.calibrator import OffroadEntropyCalibrator


def test_calibrator_batch_processing():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "Color_Images")
        os.makedirs(img_dir, exist_ok=True)

        # Create dummy calibration images
        for i in range(3):
            img = Image.fromarray(np.random.randint(0, 255, (266, 476, 3), dtype=np.uint8))
            img.save(os.path.join(img_dir, f"calib_{i}.png"))

        cache_path = os.path.join(tmpdir, "test_calib.cache")
        calibrator = OffroadEntropyCalibrator(
            dataset_dir=tmpdir,
            batch_size=1,
            input_shape=(1, 3, 266, 476),
            cache_file=cache_path
        )

        assert calibrator.get_batch_size() == 1

        batch_ptr = calibrator.get_batch()
        assert batch_ptr is not None
        assert len(batch_ptr) == 1

        # Test cache writing and reading
        dummy_cache = b"TRT-101601-EntropyCalibrationCache\ninput: 3f800000\n"
        calibrator.write_calibration_cache(dummy_cache)
        assert os.path.exists(cache_path)
        read_cache = calibrator.read_calibration_cache()
        assert read_cache == dummy_cache
