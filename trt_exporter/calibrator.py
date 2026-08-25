"""
TensorRT INT8 Entropy Calibrator for off-road segmentation model.
Reuses standard ImageNet preprocessing normalization over off-road image batches.
"""

import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

try:
    import tensorrt as trt
    BaseCalibrator = trt.IInt8EntropyCalibrator2
except (ImportError, AttributeError):
    BaseCalibrator = object


class OffroadEntropyCalibrator(BaseCalibrator):
    """
    TensorRT INT8 Entropy Calibrator using preprocessed off-road dataset images.
    """
    def __init__(
        self,
        dataset_dir,
        batch_size=1,
        input_shape=(1, 3, 266, 476),
        cache_file="calibration.cache"
    ):
        if BaseCalibrator is not object:
            super().__init__()

        self.batch_size = batch_size
        self.shape = input_shape
        self.height = input_shape[2]
        self.width = input_shape[3]
        self.cache_file = cache_file
        self.dataset_dir = dataset_dir
        self.current_index = 0

        # Standard ImageNet preprocessing normalization
        self.transform = transforms.Compose([
            transforms.Resize((self.height, self.width)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.image_paths = self._find_images(dataset_dir)
        self.d_input = None

        if torch.cuda.is_available():
            self.d_input = torch.empty(self.shape, dtype=torch.float32, device="cuda")

    def _find_images(self, data_dir):
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
        paths = []
        if data_dir and os.path.exists(data_dir):
            color_dir = os.path.join(data_dir, "Color_Images")
            search_dir = color_dir if os.path.exists(color_dir) else data_dir
            if os.path.isdir(search_dir):
                for name in sorted(os.listdir(search_dir)):
                    if name.lower().endswith(valid_exts):
                        paths.append(os.path.join(search_dir, name))
        return paths

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names=None):
        if self.current_index >= len(self.image_paths):
            if len(self.image_paths) == 0 and self.current_index == 0:
                # Fallback: if no image paths found, generate 1 dummy batch for calibration
                self.current_index += 1
                batch_tensor = torch.randn(self.batch_size, 3, self.height, self.width)
            else:
                return None
        else:
            batch_images = []
            for i in range(self.batch_size):
                if self.current_index < len(self.image_paths):
                    img_path = self.image_paths[self.current_index]
                    self.current_index += 1
                    try:
                        img = Image.open(img_path).convert("RGB")
                        tensor = self.transform(img)
                    except Exception:
                        tensor = torch.zeros(3, self.height, self.width)
                    batch_images.append(tensor)

            if not batch_images:
                return None

            batch_tensor = torch.stack(batch_images)
            if batch_tensor.shape[0] < self.batch_size:
                pad = torch.zeros((self.batch_size - batch_tensor.shape[0], *batch_tensor.shape[1:]))
                batch_tensor = torch.cat([batch_tensor, pad], dim=0)

        if torch.cuda.is_available() and self.d_input is not None:
            self.d_input.copy_(batch_tensor)
            return [int(self.d_input.data_ptr())]
        
        # If CUDA memory pointer not used directly (or CPU), return numpy buffer address
        self.host_buffer = np.ascontiguousarray(batch_tensor.numpy(), dtype=np.float32)
        return [self.host_buffer.ctypes.data]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_file)), exist_ok=True)
        if isinstance(cache, (bytes, bytearray)):
            with open(self.cache_file, "wb") as f:
                f.write(cache)
        elif isinstance(cache, str):
            with open(self.cache_file, "w") as f:
                f.write(cache)
