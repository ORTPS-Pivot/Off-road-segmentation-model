import tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from offroad_perception.dataset import MaskDataset, get_transforms
from offroad_perception.config import load_config


def test_mask_dataset():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        img_dir = tmp_path / "Color_Images"
        mask_dir = tmp_path / "Segmentation"
        img_dir.mkdir()
        mask_dir.mkdir()

        # Create dummy image and mask
        dummy_img = Image.fromarray(np.ones((100, 100, 3), dtype=np.uint8) * 128)
        dummy_mask = Image.fromarray(np.array([[0, 100], [600, 10000]], dtype=np.uint16))

        dummy_img.save(img_dir / "sample_001.png")
        dummy_mask.save(mask_dir / "sample_001.png")

        config = load_config()
        img_tf, mask_tf = get_transforms(config, is_train=False)

        dataset = MaskDataset(tmp_path, transform=img_tf, mask_transform=mask_tf, return_id=True)
        assert len(dataset) == 1

        img_tensor, mask_tensor, sample_id = dataset[0]
        assert isinstance(img_tensor, torch.Tensor)
        assert isinstance(mask_tensor, torch.Tensor)
        assert sample_id == "sample_001.png"
        assert img_tensor.shape[0] == 3
