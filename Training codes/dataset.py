import os
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class Histopathological_Image_Patch_Dataset(Dataset):
    def __init__(self, root_source, root_target, transform=None):
        """
        To load source image patches of size 256x256x3 and target image patches of size 256x256x3 for Validation and testing purposes of our model

        Args:
            root_source = Directory with source image patches (256x256).
            root_target = Directory with the target image patches (256x256).
            transform = transforms to be applied on images.
        """
        self.root_source = root_source
        self.root_target = root_target
        self.transform = transform

        self.source_images = [os.path.join(root_source, fname) for fname in os.listdir(root_source)]
        self.target_images = [os.path.join(root_target, fname) for fname in os.listdir(root_target)]

    def __len__(self):
        return len(self.source_images)

    def __getitem__(self, index):
        target_image_path = self.target_images[index]
        target_patch = Image.open(target_image_path).convert("RGB")

        # Loading source image patch based on index
        source_image_path = self.source_images[index]
        source_patch = Image.open(source_image_path).convert("RGB")

        target_patch = np.array(target_patch)
        source_patch = np.array(source_patch)

        if self.transform:
            augmentations = self.transform(image=target_patch, image0=source_patch)
            source_patch = augmentations["image0"]
            target_patch = augmentations["image"]

        return target_patch, source_patch



