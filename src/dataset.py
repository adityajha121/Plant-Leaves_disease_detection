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
        self.lr_imgs, self.hr_imgs = [], []

        files = sorted(f for f in os.listdir(hr_dir) if f.lower().endswith(".png"))
        for fn in files:
            lp = os.path.join(lr_dir, fn)
            hp = os.path.join(hr_dir, fn)
            if not (os.path.exists(lp) and os.path.exists(hp)):
                continue
            lr = np.array(Image.open(lp).convert("RGB"))
            hr = np.array(Image.open(hp).convert("RGB"))
            assert lr.shape == (32, 32, 3) and hr.shape == (128, 128, 3), fn
            self.lr_imgs.append(lr)
            self.hr_imgs.append(hr)

    def __len__(self):
        return len(self.lr_imgs)

    def __getitem__(self, idx):
        lr = self.lr_imgs[idx].copy()
        hr = self.hr_imgs[idx].copy()

        if self.augment:
            if random.random() < 0.5:
                lr = lr[:, ::-1, :]
                hr = hr[:, ::-1, :]
            if random.random() < 0.5:
                lr = lr[::-1, :, :]
                hr = hr[::-1, :, :]
            k = random.randint(0, 3)
            if k > 0:
                lr = np.rot90(lr, k=k, axes=(0, 1))
                hr = np.rot90(hr, k=k, axes=(0, 1))
            if random.random() < self.rgb_perm_prob:
                perm = random.choice(RGB_PERMS)
                lr = lr[:, :, perm]
                hr = hr[:, :, perm]

        lr = np.ascontiguousarray(lr)
        hr = np.ascontiguousarray(hr)

        # Normalize to [-1, 1]
        lr_t = torch.from_numpy(lr).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        return lr_t, hr_t
