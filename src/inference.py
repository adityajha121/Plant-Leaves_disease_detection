import os
import argparse

import numpy as np
import pandas as pd
from PIL import Image

import torch

from models import RRDBNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True, help="Path to data/ directory")
    p.add_argument("--checkpoints", required=True, nargs="+",
                   help="One or more checkpoint files to ensemble")
    p.add_argument("--output",      default="submission.csv")
    p.add_argument("--batch_size",  type=int, default=4)
    return p.parse_args()


def load_generator(ckpt_path, device):
    # Load checkpoint and auto-detect architecture width from the saved metadata.
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_feat    = ck.get("num_feat", 64)
    num_block   = ck.get("num_block", 23)
    num_grow_ch = ck.get("num_grow_ch", 32)

    model = RRDBNet(
        num_feat=num_feat, num_block=num_block, num_grow_ch=num_grow_ch
    ).to(device)
    model.load_state_dict(ck["model_state"])

    # Apply EMA shadow weights for stable inference
    if "ema_shadow" in ck:
        sd = model.state_dict()
        for k, v in ck["ema_shadow"].items():
            if k in sd:
                sd[k].copy_(v.to(device))
    model.eval()
    return model, num_feat


@torch.no_grad()
def tta_x8_mean(model, lr_batch):
    # 8-way D4 test-time augmentation: 4 rotations x 2 flips.
    # Each variant is processed through the model, then inverse-transformed
    # back, and all 8 predictions are averaged.
    variants = []
    for flip in (False, True):
        for k in range(4):
            x = lr_batch
            if flip:
                x = torch.flip(x, dims=[-1])
            if k > 0:
                x = torch.rot90(x, k=k, dims=[-2, -1])
