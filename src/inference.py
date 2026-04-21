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
            variants.append(x)

    stacked = torch.cat(variants, dim=0)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(stacked).float()

    out_chunks = out.chunk(8, dim=0)
    restored, i = [], 0
    for flip in (False, True):
        for k in range(4):
            y = out_chunks[i]
            if k > 0:
                y = torch.rot90(y, k=-k, dims=[-2, -1])
            if flip:
                y = torch.flip(y, dims=[-1])
            restored.append(y)
            i += 1

    return torch.stack(restored, dim=0).mean(dim=0)


def generate_submission(models, test_files, test_lr_dir, output_csv, device,
                        batch_size=4):
    # HWC row-major flatten sanity check
    _s = np.array(
        [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8
    )
    assert np.array_equal(_s.flatten(), np.arange(1, 13, dtype=np.uint8)), \
        "HWC flatten assumption failed"

    rows = []
    batch_imgs, batch_names = [], []

    for i, filename in enumerate(test_files):
        path = os.path.join(test_lr_dir, filename)
        if not os.path.exists(path):
            rows.append({"Id": filename, "Pixels": " ".join(["0"] * 49152)})
            continue

        lr = np.array(Image.open(path).convert("RGB"))
        lr_tensor = (
            torch.from_numpy(lr).permute(2, 0, 1).float().div(127.5).sub(1.0)
        )
        batch_imgs.append(lr_tensor)
        batch_names.append(filename)

        flush = (len(batch_imgs) == batch_size) or (i == len(test_files) - 1)
        if flush and batch_imgs:
            batch = torch.stack(batch_imgs, dim=0).to(device, non_blocking=True)

            # Ensemble: average TTA predictions across all models
            sr_sum = None
            for model in models:
                sr = tta_x8_mean(model, batch)
                sr_sum = sr if sr_sum is None else sr_sum + sr
            sr_avg = sr_sum / len(models)

