import torch
#!pip install albumentations
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_DIR = "data/Train_Patches"
VAL_DIR = "data/Val"
TEST_DIR = "data/Test"
BATCH_SIZE = 1
LEARNING_RATE = 2e-4
LAMBDA_IDENTITY = 0.5    # 0.5 is a better starting value
LAMBDA_CYCLE = 10
NUM_WORKERS = 12
NUM_EPOCHS = 25    #original paper of cycleGAN use 200 epochs
LOAD_MODEL = True
SAVE_MODEL = True
CHECKPOINT_GENERATOR_SOURCE = "gensource"
CHECKPOINT_GENERATOR_TARGET = "gentarget"
CHECKPOINT_DISCRIMINATOR_SOURCE = "criticsource"
CHECKPOINT_DISCRIMINATOR_TARGET = "critictarget"



Train_transforms = A.Compose(
    [
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),  
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),              
        ToTensorV2()
    ],
    additional_targets={"image0": "image"},
)


Val_transforms = A.Compose(
    [
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
        ToTensorV2()
    ],
    additional_targets={"image0": "image"},
)

