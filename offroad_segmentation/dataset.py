import os
from PIL import Image
from torch.utils.data import Dataset
from .taxonomy import convert_mask


class MaskDataset(Dataset):
    """
    PyTorch Dataset for Off-road terrain segmentation.
    Loads RGB color images and segmentation masks, mapping raw pixel values to class IDs.
    """
    def __init__(self, data_dir, transform=None, mask_transform=None, return_name=False):
        self.image_dir = os.path.join(data_dir, "Color_Images")
        self.mask_dir = os.path.join(data_dir, "Segmentation")

        self.transform = transform
        self.mask_transform = mask_transform
        self.return_name = return_name

        if os.path.exists(self.image_dir):
            self.data_ids = sorted([f for f in os.listdir(self.image_dir) if not f.startswith(".")])
        else:
            self.data_ids = []

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        name = self.data_ids[idx]

        img_path = os.path.join(self.image_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask)

        if self.transform:
            image = self.transform(image)

        if self.mask_transform:
            mask = self.mask_transform(mask) * 255

        if self.return_name:
            return image, mask, name
        return image, mask
