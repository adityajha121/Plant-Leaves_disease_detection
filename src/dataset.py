import os
import random
import itertools

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


RGB_PERMS = list(itertools.permutations([0, 1, 2]))


class PairedSRDataset(Dataset):
    # Caches all images in RAM on construction (works for 1642 small images).
    # Augmentations: D4 symmetry (flips + 90-deg rotations) + RGB permutation.
    # All augmentations are label-preserving for this task.

    def __init__(self, lr_dir, hr_dir, augment=True, rgb_perm_prob=0.3):
        self.augment = augment
        self.rgb_perm_prob = rgb_perm_prob
